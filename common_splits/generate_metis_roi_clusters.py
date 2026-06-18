#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from math import ceil
from pathlib import Path

import numpy as np


LOGGER = logging.getLogger("generate_metis_roi_clusters")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a fixed ROI cluster file for ALTER+BGA using METIS on a group-average connectivity graph."
    )
    parser.add_argument(
        "--bundle_path",
        type=Path,
        required=True,
        help="Path to the ABIDE bundle .npy file containing a dict with key 'corr'.",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        required=True,
        help="Where to save the output .npz cluster file.",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=16,
        help="Target patch size used to derive the number of clusters.",
    )
    parser.add_argument(
        "--cluster_count",
        type=int,
        default=None,
        help="Optional explicit number of METIS clusters. Overrides patch_size if provided.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=12,
        help="Retain top-k mean absolute connectivity neighbors per ROI before running METIS.",
    )
    parser.add_argument(
        "--positive_only",
        action="store_true",
        help="Use mean positive connectivity instead of mean absolute connectivity.",
    )
    parser.add_argument(
        "--split_path",
        type=Path,
        default=None,
        help="Optional split .npz file. If provided, only train_idx subjects are used to build the group graph.",
    )
    parser.add_argument(
        "--use_rrwp_embedding",
        action="store_true",
        help="Augment ROI connectivity profiles with ALTER-style RRWP embeddings before METIS.",
    )
    parser.add_argument(
        "--rrwp_dim",
        type=int,
        default=32,
        help="RRWP walk length/embedding dimension used when --use_rrwp_embedding is set.",
    )
    parser.add_argument(
        "--rrwp_feature_weight",
        type=float,
        default=0.2,
        help="Scale applied to RRWP features before concatenating with connectivity profiles.",
    )
    parser.add_argument(
        "--llm_similarity_path",
        type=Path,
        default=None,
        help="Optional .npy ROI biological similarity matrix generated from LLM annotations.",
    )
    parser.add_argument(
        "--fc_similarity_weight",
        type=float,
        default=1.0,
        help="Weight for the functional-connectivity graph when combining METIS priors.",
    )
    parser.add_argument(
        "--rrwp_similarity_weight",
        type=float,
        default=0.0,
        help="Weight for the RRWP-augmented similarity graph when combining METIS priors.",
    )
    parser.add_argument(
        "--llm_similarity_weight",
        type=float,
        default=0.0,
        help="Weight for the LLM biological similarity matrix when combining METIS priors.",
    )
    parser.add_argument(
        "--log_path",
        type=Path,
        default=None,
        help="Optional log file path for cluster generation details.",
    )
    return parser.parse_args()


def configure_logger(log_path: Path | None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=handlers,
        force=True,
    )


def load_corr(bundle_path: Path) -> np.ndarray:
    payload = np.load(bundle_path, allow_pickle=True).item()
    if "corr" not in payload:
        raise KeyError(f"'corr' key not found in bundle: {bundle_path}")
    corr = np.asarray(payload["corr"], dtype=np.float32)
    if corr.ndim != 3:
        raise ValueError(f"Expected corr with shape [subjects, nodes, nodes], got {corr.shape}")
    return corr


def maybe_select_train_subjects(corr: np.ndarray, split_path: Path | None) -> np.ndarray:
    if split_path is None:
        return corr
    split = np.load(split_path, allow_pickle=True)
    if "train_idx" not in split:
        raise KeyError(f"'train_idx' not found in split file: {split_path}")
    train_idx = np.asarray(split["train_idx"], dtype=np.int64)
    return corr[train_idx]


def build_group_graph(corr: np.ndarray, top_k: int, positive_only: bool) -> np.ndarray:
    if positive_only:
        avg = corr.mean(axis=0)
        avg = np.clip(avg, a_min=0.0, a_max=None)
    else:
        avg = np.abs(corr).mean(axis=0)
    np.fill_diagonal(avg, 0.0)

    num_nodes = avg.shape[0]
    keep = np.zeros_like(avg, dtype=bool)
    for i in range(num_nodes):
        row = avg[i]
        neighbor_idx = np.argsort(row)[-top_k:]
        keep[i, neighbor_idx] = True
    keep = keep | keep.T
    graph = np.where(keep, avg, 0.0)
    np.fill_diagonal(graph, 0.0)
    return graph


def row_normalize(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norm, eps)


def compute_rrwp_embedding(graph: np.ndarray, walk_length: int) -> np.ndarray:
    if walk_length <= 0:
        raise ValueError("rrwp_dim must be positive")

    graph = np.asarray(graph, dtype=np.float32)
    num_nodes = graph.shape[0]
    degree = graph.sum(axis=1, keepdims=True)
    transition = graph / np.maximum(degree, 1e-8)

    embeddings = [np.ones(num_nodes, dtype=np.float32)]
    power = transition.copy()
    for _ in range(1, walk_length):
        embeddings.append(np.diag(power).astype(np.float32))
        power = power @ transition
    return np.stack(embeddings, axis=1)


def build_rrwp_augmented_graph(
    group_graph: np.ndarray,
    top_k: int,
    rrwp_dim: int,
    rrwp_feature_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    if rrwp_feature_weight < 0:
        raise ValueError("rrwp_feature_weight must be non-negative")

    rrwp_embedding = compute_rrwp_embedding(group_graph, rrwp_dim)
    connectivity_features = row_normalize(group_graph)
    rrwp_features = row_normalize(rrwp_embedding) * rrwp_feature_weight
    roi_features = np.concatenate([connectivity_features, rrwp_features], axis=1)
    roi_features = row_normalize(roi_features)
    similarity = roi_features @ roi_features.T
    similarity = np.clip(similarity, a_min=0.0, a_max=None)
    np.fill_diagonal(similarity, 0.0)

    num_nodes = similarity.shape[0]
    keep = np.zeros_like(similarity, dtype=bool)
    for i in range(num_nodes):
        row = similarity[i]
        neighbor_idx = np.argsort(row)[-top_k:]
        keep[i, neighbor_idx] = True
    keep = keep | keep.T
    augmented_graph = np.where(keep, similarity, 0.0).astype(np.float32)
    np.fill_diagonal(augmented_graph, 0.0)
    return augmented_graph, rrwp_embedding.astype(np.float32)


def load_llm_similarity(path: Path, expected_nodes: int) -> np.ndarray:
    matrix = np.asarray(np.load(path), dtype=np.float32)
    if matrix.shape != (expected_nodes, expected_nodes):
        raise ValueError(
            f"Expected LLM similarity shape {(expected_nodes, expected_nodes)}, got {matrix.shape}"
        )
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=1.0, neginf=0.0)
    matrix = np.clip(matrix, a_min=0.0, a_max=None)
    matrix = (matrix + matrix.T) / 2.0
    np.fill_diagonal(matrix, 0.0)
    max_value = float(matrix.max())
    if max_value > 0:
        matrix = matrix / max_value
    return matrix.astype(np.float32)


def topk_sparsify(graph: np.ndarray, top_k: int) -> np.ndarray:
    num_nodes = graph.shape[0]
    keep = np.zeros_like(graph, dtype=bool)
    for i in range(num_nodes):
        row = graph[i]
        neighbor_idx = np.argsort(row)[-top_k:]
        keep[i, neighbor_idx] = True
    keep = keep | keep.T
    sparse = np.where(keep, graph, 0.0).astype(np.float32)
    np.fill_diagonal(sparse, 0.0)
    return sparse


def combine_metis_priors(
    fc_graph: np.ndarray,
    rrwp_graph: np.ndarray | None,
    llm_graph: np.ndarray | None,
    fc_weight: float,
    rrwp_weight: float,
    llm_weight: float,
    top_k: int,
) -> np.ndarray:
    if fc_weight < 0 or rrwp_weight < 0 or llm_weight < 0:
        raise ValueError("METIS graph weights must be non-negative")

    total_weight = fc_weight + rrwp_weight + llm_weight
    if total_weight <= 0:
        raise ValueError("At least one METIS graph weight must be positive")

    combined = np.zeros_like(fc_graph, dtype=np.float32)
    combined += (fc_weight / total_weight) * fc_graph.astype(np.float32)
    if rrwp_graph is not None and rrwp_weight > 0:
        combined += (rrwp_weight / total_weight) * rrwp_graph.astype(np.float32)
    if llm_graph is not None and llm_weight > 0:
        combined += (llm_weight / total_weight) * llm_graph.astype(np.float32)

    combined = np.nan_to_num(combined, nan=0.0, posinf=1.0, neginf=0.0)
    combined = np.clip(combined, a_min=0.0, a_max=None)
    np.fill_diagonal(combined, 0.0)
    return topk_sparsify(combined, top_k)


def run_metis(graph: np.ndarray, cluster_count: int) -> np.ndarray:
    try:
        import pymetis  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pymetis is required to generate METIS ROI clusters. "
            "Install it in the active environment before running this script."
        ) from exc

    adjacency = []
    for i in range(graph.shape[0]):
        neighbors = np.where(graph[i] > 0)[0]
        adjacency.append(neighbors.tolist())

    # Use the adjacency structure only for the first working version.
    # This is still a substantial improvement over sequential index-based patching,
    # and avoids the nested-list edge-weight format issues seen with pymetis.
    _, membership = pymetis.part_graph(cluster_count, adjacency=adjacency)
    return np.asarray(membership, dtype=np.int64)


def cluster_ids_to_layout(cluster_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_ids = np.unique(cluster_ids)
    clusters = [np.where(cluster_ids == cluster_id)[0] for cluster_id in unique_ids]
    max_cluster_size = max(len(cluster) for cluster in clusters)
    cluster_index = np.zeros((len(clusters), max_cluster_size), dtype=np.int64)
    cluster_mask = np.zeros((len(clusters), max_cluster_size), dtype=bool)
    for idx, cluster in enumerate(clusters):
        cluster_index[idx, : len(cluster)] = cluster
        cluster_mask[idx, : len(cluster)] = True
    return cluster_index, cluster_mask


def main() -> None:
    args = parse_args()
    configure_logger(args.log_path)
    LOGGER.info("Loading connectivity bundle: %s", args.bundle_path)
    corr = load_corr(args.bundle_path)
    corr = maybe_select_train_subjects(corr, args.split_path)
    num_nodes = corr.shape[1]
    cluster_count = args.cluster_count or ceil(num_nodes / args.patch_size)
    LOGGER.info(
        "Building METIS graph from %d subjects, %d nodes, cluster_count=%d, top_k=%d",
        corr.shape[0],
        num_nodes,
        cluster_count,
        args.top_k,
    )
    graph = build_group_graph(corr, top_k=args.top_k, positive_only=args.positive_only)
    metis_graph = graph
    rrwp_embedding = None
    rrwp_graph = None
    if args.use_rrwp_embedding:
        LOGGER.info(
            "Using RRWP-augmented ROI features before METIS: rrwp_dim=%d, rrwp_feature_weight=%.4f",
            args.rrwp_dim,
            args.rrwp_feature_weight,
        )
        rrwp_graph, rrwp_embedding = build_rrwp_augmented_graph(
            group_graph=graph,
            top_k=args.top_k,
            rrwp_dim=args.rrwp_dim,
            rrwp_feature_weight=args.rrwp_feature_weight,
        )
        metis_graph = rrwp_graph
    llm_graph = None
    if args.llm_similarity_path is not None:
        LOGGER.info("Loading LLM biological similarity prior: %s", args.llm_similarity_path)
        llm_graph = load_llm_similarity(args.llm_similarity_path, expected_nodes=num_nodes)

    if args.llm_similarity_path is not None or args.rrwp_similarity_weight > 0:
        LOGGER.info(
            "Combining METIS priors: fc_weight=%.4f rrwp_weight=%.4f llm_weight=%.4f",
            args.fc_similarity_weight,
            args.rrwp_similarity_weight,
            args.llm_similarity_weight,
        )
        metis_graph = combine_metis_priors(
            fc_graph=graph,
            rrwp_graph=rrwp_graph,
            llm_graph=llm_graph,
            fc_weight=args.fc_similarity_weight,
            rrwp_weight=args.rrwp_similarity_weight,
            llm_weight=args.llm_similarity_weight,
            top_k=args.top_k,
        )
    cluster_ids = run_metis(metis_graph, cluster_count)
    cluster_index, cluster_mask = cluster_ids_to_layout(cluster_ids)
    cluster_sizes = cluster_mask.sum(axis=1)
    LOGGER.info(
        "Generated %d clusters. min_size=%d max_size=%d mean_size=%.2f",
        len(cluster_sizes),
        int(cluster_sizes.min()),
        int(cluster_sizes.max()),
        float(cluster_sizes.mean()),
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        cluster_ids=cluster_ids,
        cluster_index=cluster_index,
        cluster_mask=cluster_mask,
        group_graph=graph,
        metis_graph=metis_graph,
        cluster_count=cluster_count,
        top_k=args.top_k,
        positive_only=args.positive_only,
        use_rrwp_embedding=args.use_rrwp_embedding,
        rrwp_dim=args.rrwp_dim,
        rrwp_feature_weight=args.rrwp_feature_weight,
        llm_similarity_path=str(args.llm_similarity_path) if args.llm_similarity_path else "",
        fc_similarity_weight=args.fc_similarity_weight,
        rrwp_similarity_weight=args.rrwp_similarity_weight,
        llm_similarity_weight=args.llm_similarity_weight,
    )
    if rrwp_embedding is not None:
        payload["rrwp_embedding"] = rrwp_embedding
        payload["rrwp_group_graph"] = rrwp_graph
    if llm_graph is not None:
        payload["llm_similarity_graph"] = llm_graph
    if args.llm_similarity_path is not None or args.rrwp_similarity_weight > 0:
        payload["combined_group_graph"] = metis_graph
    np.savez(args.output_path, **payload)
    LOGGER.info("Saved cluster file: %s", args.output_path)
    print(args.output_path)


if __name__ == "__main__":
    main()
