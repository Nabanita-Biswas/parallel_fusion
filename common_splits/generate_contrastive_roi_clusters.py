#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import logging
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


LOGGER = logging.getLogger("generate_contrastive_roi_clusters")


class ROIProjection(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        embedding_dim: int,
        dropout: float,
        cluster_count: int,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.cluster_head = nn.Linear(embedding_dim, cluster_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Learn ROI embeddings with a self-supervised contrastive loss and "
            "write BGA-compatible cluster files."
        )
    )
    parser.add_argument("--bundle_path", type=Path, required=True)
    parser.add_argument("--split_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--weights_dir", type=Path, required=True)
    parser.add_argument("--log_path", type=Path, required=True)
    parser.add_argument("--case", choices=["fc", "fc_rrwp", "fc_llm", "fc_rrwp_llm"], required=True)
    parser.add_argument("--llm_similarity_path", type=Path, default=None)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--cluster_count", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=12)
    parser.add_argument("--positive_top_k", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--rrwp_dim", type=int, default=32)
    parser.add_argument("--fc_weight", type=float, default=1.0)
    parser.add_argument("--rrwp_weight", type=float, default=0.25)
    parser.add_argument("--llm_weight", type=float, default=0.25)
    parser.add_argument("--balance_weight", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def configure_logger(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)],
        force=True,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_corr(bundle_path: Path, split_path: Path) -> np.ndarray:
    payload = np.load(bundle_path, allow_pickle=True).item()
    if "corr" not in payload:
        raise KeyError(f"'corr' key not found in bundle: {bundle_path}")
    split = np.load(split_path, allow_pickle=True)
    if "train_idx" not in split:
        raise KeyError(f"'train_idx' key not found in split: {split_path}")
    corr = np.asarray(payload["corr"], dtype=np.float32)
    train_idx = np.asarray(split["train_idx"], dtype=np.int64)
    return corr[train_idx]


def row_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(denom, eps)


def minmax_graph(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
    x = np.clip((x + x.T) / 2.0, a_min=0.0, a_max=None)
    np.fill_diagonal(x, 0.0)
    max_value = float(x.max())
    if max_value > 0:
        x = x / max_value
    return x.astype(np.float32)


def build_fc_graph(corr: np.ndarray) -> np.ndarray:
    graph = np.abs(corr).mean(axis=0)
    np.fill_diagonal(graph, 0.0)
    return minmax_graph(graph)


def compute_rrwp_embedding(graph: np.ndarray, walk_length: int) -> np.ndarray:
    graph = np.asarray(graph, dtype=np.float32)
    degree = graph.sum(axis=1, keepdims=True)
    transition = graph / np.maximum(degree, 1e-8)
    embeddings = [np.ones(graph.shape[0], dtype=np.float32)]
    power = transition.copy()
    for _ in range(1, walk_length):
        embeddings.append(np.diag(power).astype(np.float32))
        power = power @ transition
    return row_normalize(np.stack(embeddings, axis=1).astype(np.float32))


def load_llm_similarity(path: Path | None, num_nodes: int) -> np.ndarray:
    if path is None:
        raise ValueError("--llm_similarity_path is required for fc_llm and fc_rrwp_llm cases")
    matrix = np.asarray(np.load(path), dtype=np.float32)
    if matrix.shape != (num_nodes, num_nodes):
        raise ValueError(f"Expected LLM similarity shape {(num_nodes, num_nodes)}, got {matrix.shape}")
    return minmax_graph(matrix)


def topk_sparsify(graph: np.ndarray, top_k: int) -> np.ndarray:
    keep = np.zeros_like(graph, dtype=bool)
    for i in range(graph.shape[0]):
        idx = np.argsort(graph[i])[-top_k:]
        keep[i, idx] = True
    keep = keep | keep.T
    sparse = np.where(keep, graph, 0.0).astype(np.float32)
    np.fill_diagonal(sparse, 0.0)
    return sparse


def build_features_and_target(args: argparse.Namespace, corr: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    fc_graph = build_fc_graph(corr)
    feature_blocks = [row_normalize(fc_graph)]
    target = args.fc_weight * fc_graph
    aux: dict[str, np.ndarray] = {"fc_graph": fc_graph}

    if args.case in {"fc_rrwp", "fc_rrwp_llm"}:
        rrwp = compute_rrwp_embedding(fc_graph, args.rrwp_dim)
        rrwp_graph = minmax_graph(row_normalize(rrwp) @ row_normalize(rrwp).T)
        feature_blocks.append(rrwp)
        target = target + args.rrwp_weight * rrwp_graph
        aux["rrwp_embedding"] = rrwp
        aux["rrwp_graph"] = rrwp_graph

    if args.case in {"fc_llm", "fc_rrwp_llm"}:
        llm_graph = load_llm_similarity(args.llm_similarity_path, fc_graph.shape[0])
        feature_blocks.append(row_normalize(llm_graph))
        target = target + args.llm_weight * llm_graph
        aux["llm_similarity_graph"] = llm_graph

    target = minmax_graph(target)
    features = row_normalize(np.concatenate(feature_blocks, axis=1).astype(np.float32))
    return features, target, aux


def make_target_distribution(graph: np.ndarray, positive_top_k: int) -> np.ndarray:
    target = np.zeros_like(graph, dtype=np.float32)
    for i in range(graph.shape[0]):
        row = graph[i].copy()
        row[i] = 0.0
        pos_idx = np.argsort(row)[-positive_top_k:]
        vals = row[pos_idx]
        if float(vals.sum()) <= 0:
            vals = np.ones_like(vals, dtype=np.float32)
        target[i, pos_idx] = vals / np.maximum(vals.sum(), 1e-8)
    return target


def train_embeddings(
    features: np.ndarray,
    target_distribution: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[ROIProjection, np.ndarray, list[dict[str, float]]]:
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    target = torch.as_tensor(target_distribution, dtype=torch.float32, device=device)
    model = ROIProjection(
        input_dim=features.shape[1],
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        cluster_count=args.cluster_count,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history: list[dict[str, float]] = []
    best_loss = math.inf
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        z = model(x)
        logits = (z @ z.T) / args.temperature
        logits = logits.masked_fill(torch.eye(logits.shape[0], dtype=torch.bool, device=device), -1e9)
        log_prob = F.log_softmax(logits, dim=1)
        contrastive_loss = -(target * log_prob).sum(dim=1).mean()

        assign_logits = model.cluster_head(z)
        cluster_prob = F.softmax(assign_logits, dim=1).mean(dim=0)
        uniform = torch.full_like(cluster_prob, 1.0 / cluster_prob.numel())
        balance_loss = F.mse_loss(cluster_prob, uniform)

        loss = contrastive_loss + args.balance_weight * balance_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        record = {
            "epoch": float(epoch),
            "loss": float(loss.detach().cpu()),
            "contrastive_loss": float(contrastive_loss.detach().cpu()),
            "balance_loss": float(balance_loss.detach().cpu()),
        }
        history.append(record)
        if record["loss"] < best_loss:
            best_loss = record["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 25 == 0 or epoch == args.epochs - 1:
            LOGGER.info(
                "Epoch[%d/%d] loss=%.6f contrastive=%.6f balance=%.6f",
                epoch,
                args.epochs,
                record["loss"],
                record["contrastive_loss"],
                record["balance_loss"],
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        embeddings = model(x).detach().cpu().numpy().astype(np.float32)
    return model, embeddings, history


def kmeans(x: np.ndarray, cluster_count: int, seed: int, iterations: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(x.shape[0], size=cluster_count, replace=False)].copy()
    labels = np.zeros(x.shape[0], dtype=np.int64)
    for _ in range(iterations):
        distances = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1).astype(np.int64)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for cluster_id in range(cluster_count):
            members = x[labels == cluster_id]
            if len(members) == 0:
                centers[cluster_id] = x[rng.integers(0, x.shape[0])]
            else:
                centers[cluster_id] = members.mean(axis=0)
    return labels


def cluster_ids_to_layout(cluster_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_ids = np.unique(cluster_ids)
    clusters = [np.where(cluster_ids == cluster_id)[0] for cluster_id in unique_ids]
    max_size = max(len(cluster) for cluster in clusters)
    cluster_index = np.zeros((len(clusters), max_size), dtype=np.int64)
    cluster_mask = np.zeros((len(clusters), max_size), dtype=bool)
    for row, members in enumerate(clusters):
        cluster_index[row, : len(members)] = members
        cluster_mask[row, : len(members)] = True
    return cluster_index, cluster_mask


def save_history(path: Path, history: list[dict[str, float]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "contrastive_loss", "balance_loss"])
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    args = parse_args()
    configure_logger(args.log_path)
    set_seed(args.seed)
    device = choose_device(args.device)
    LOGGER.info("Using device: %s", device)
    LOGGER.info("Case: %s", args.case)

    corr = load_corr(args.bundle_path, args.split_path)
    num_nodes = corr.shape[1]
    cluster_count = args.cluster_count or math.ceil(num_nodes / args.patch_size)
    args.cluster_count = cluster_count
    LOGGER.info(
        "Loaded train corr: subjects=%d nodes=%d cluster_count=%d",
        corr.shape[0],
        num_nodes,
        cluster_count,
    )

    features, target_graph, aux = build_features_and_target(args, corr)
    target_distribution = make_target_distribution(target_graph, args.positive_top_k)
    model, embeddings, history = train_embeddings(features, target_distribution, args, device)
    cluster_ids = kmeans(embeddings, cluster_count=cluster_count, seed=args.seed)
    cluster_index, cluster_mask = cluster_ids_to_layout(cluster_ids)
    cluster_weight = cluster_mask.astype(np.float32)
    cluster_sizes = cluster_mask.sum(axis=1)
    LOGGER.info(
        "Generated contrastive clusters: n=%d min=%d max=%d mean=%.2f",
        len(cluster_sizes),
        int(cluster_sizes.min()),
        int(cluster_sizes.max()),
        float(cluster_sizes.mean()),
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.weights_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_path,
        cluster_ids=cluster_ids,
        cluster_index=cluster_index,
        cluster_mask=cluster_mask,
        cluster_weight=cluster_weight,
        group_graph=target_graph,
        contrastive_embeddings=embeddings,
        contrastive_features=features,
        case=args.case,
        cluster_count=cluster_count,
        patch_size=args.patch_size,
        top_k=args.top_k,
        positive_top_k=args.positive_top_k,
        **aux,
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "input_dim": features.shape[1],
            "embedding_dim": args.embedding_dim,
            "history": history,
        },
        args.weights_dir / "best_model.pt",
    )
    torch.save(model.state_dict(), args.weights_dir / "model.pt")
    np.save(args.weights_dir / "training_process.npy", np.asarray(history, dtype=object))
    np.save(args.weights_dir / "roi_embeddings.npy", embeddings)
    save_history(args.weights_dir / "training_process.csv", history)
    LOGGER.info("Saved cluster file: %s", args.output_path)
    LOGGER.info("Saved contrastive weights: %s", args.weights_dir)
    print(args.output_path)


if __name__ == "__main__":
    main()
