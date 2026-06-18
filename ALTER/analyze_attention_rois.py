#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alter.models import model_factory  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract ROI attention/importance from saved ALTER+BGA/METIS fold models."
    )
    parser.add_argument("--bundle_path", default="/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock.npy")
    parser.add_argument("--fold_dir", default="/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_label_stratified_10fold_seed42")
    parser.add_argument("--result_root", default="/home/user/ankit/Brain_graph1/ALTER/result")
    parser.add_argument("--result_dirs", nargs=10, required=True)
    parser.add_argument("--cluster_dir", default=None)
    parser.add_argument("--label", default="model")
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--bga_dropout", type=float, default=0.1)
    parser.add_argument("--bga_residual_gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bga_gate_init", type=float, default=0.25)
    parser.add_argument("--bga_gate_type", default="global")
    parser.add_argument("--bga_cluster_quality_weighting", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--bga_cluster_quality_alpha", type=float, default=1.0)
    parser.add_argument("--bga_cluster_quality_min", type=float, default=0.25)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument("--output_dir", default="/home/user/ankit/Brain_graph1/ALTER/failure_analysis/attention_rois")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_bundle(path: Path):
    bundle = np.load(path, allow_pickle=True).item()
    time_series = bundle["timeseires"].astype(np.float32)
    corr = bundle["corr"].astype(np.float32)
    labels = bundle["label"].astype(int)
    time_series = (time_series - time_series.mean()) / (time_series.std() + 1e-8)
    return time_series, corr, labels


def make_config(node_count: int, time_count: int, device: torch.device, args: argparse.Namespace, cluster_file: str | None):
    return OmegaConf.create(
        {
            "device": str(device),
            "dataset": {
                "node_sz": node_count,
                "node_feature_sz": node_count,
                "timeseries_sz": time_count,
            },
            "model": {
                "name": "BrainNetworkTransformer",
                "sizes": [360, 100],
                "pooling": [False, True],
                "pos_encoding": "rrwp",
                "orthogonal": True,
                "freeze_center": True,
                "project_assignment": True,
                "pos_embed_dim": 32,
                "use_bga": True,
                "bga_patch_size": args.patch_size,
                "bga_use_patch_attn": True,
                "bga_dropout": args.bga_dropout,
                "bga_cluster_file": cluster_file,
                "bga_residual_gate": args.bga_residual_gate,
                "bga_gate_init": args.bga_gate_init,
                "bga_gate_type": args.bga_gate_type,
                "bga_cluster_quality_weighting": args.bga_cluster_quality_weighting,
                "bga_cluster_quality_alpha": args.bga_cluster_quality_alpha,
                "bga_cluster_quality_min": args.bga_cluster_quality_min,
            },
        }
    )


def resolve_result_dir(result_root: Path, item: str) -> Path:
    path = Path(item)
    if not path.is_absolute():
        path = result_root / path
    if not (path / "best_model.pt").exists():
        raise FileNotFoundError(f"Missing best_model.pt in {path}")
    return path


def cluster_file_for_fold(cluster_dir: str | None, fold_idx: int) -> str | None:
    if not cluster_dir:
        return None
    return str(Path(cluster_dir) / f"fold_{fold_idx:02d}_clusters.npz")


@torch.no_grad()
def run_fold_attention(model, time_series, corr, sample_ids, batch_size, device):
    attention_sum = None
    count = 0
    for start in range(0, len(sample_ids), batch_size):
        ids = sample_ids[start:start + batch_size]
        ts = torch.from_numpy(time_series[ids]).float().to(device)
        node_feature = torch.from_numpy(corr[ids]).float().to(device)
        _ = model(ts, node_feature)
        attention_list = model.get_attention_weights()
        valid_attention = [att for att in attention_list if att is not None]
        if not valid_attention:
            continue
        att = valid_attention[0].detach().abs().cpu()
        batch_mean = att.mean(dim=0).numpy()
        attention_sum = batch_mean if attention_sum is None else attention_sum + batch_mean
        count += 1
    if attention_sum is None or count == 0:
        raise RuntimeError("No attention weights were collected")
    return attention_sum / count


def write_roi_csv(path: Path, roi_score: np.ndarray, top_k: int) -> None:
    order = np.argsort(roi_score)[::-1]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "roi_index", "attention_strength"])
        for rank, roi in enumerate(order[:top_k], start=1):
            writer.writerow([rank, int(roi), f"{roi_score[roi]:.8f}"])


def plot_attention_heatmap(path: Path, matrix: np.ndarray, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    vmax = np.percentile(matrix, 99)
    im = ax.imshow(matrix, cmap="magma", vmin=0.0, vmax=vmax)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("ROI")
    ax.set_ylabel("ROI")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Mean attention")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_root = Path(args.result_root)
    result_dirs = [resolve_result_dir(result_root, item) for item in args.result_dirs]
    device = choose_device(args.device)
    time_series, corr, _ = load_bundle(Path(args.bundle_path))
    node_count = corr.shape[1]
    time_count = time_series.shape[2]

    fold_attentions: List[np.ndarray] = []
    for fold_idx, result_dir in enumerate(result_dirs):
        split = np.load(Path(args.fold_dir) / f"fold_{fold_idx:02d}.npz", allow_pickle=True)
        test_idx = np.asarray(split["test_idx"], dtype=np.int64)
        cluster_file = cluster_file_for_fold(args.cluster_dir, fold_idx)
        cfg = make_config(node_count, time_count, device, args, cluster_file)
        model = model_factory(cfg).to(device)
        state = torch.load(result_dir / "best_model.pt", map_location=device)
        model.load_state_dict(state, strict=True)
        model.eval()
        fold_att = run_fold_attention(model, time_series, corr, test_idx, args.batch_size, device)
        fold_attentions.append(fold_att)

    mean_attention = np.mean(fold_attentions, axis=0)
    roi_score = mean_attention.sum(axis=0) + mean_attention.sum(axis=1)
    np.save(output_dir / f"{args.label}_mean_attention.npy", mean_attention)
    write_roi_csv(output_dir / f"{args.label}_top_rois.csv", roi_score, args.top_k)
    plot_attention_heatmap(output_dir / f"{args.label}_attention_heatmap.png", mean_attention, args.label)
    print(output_dir / f"{args.label}_top_rois.csv")
    print(output_dir / f"{args.label}_attention_heatmap.png")


if __name__ == "__main__":
    main()
