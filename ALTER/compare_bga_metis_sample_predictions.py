#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alter.models import model_factory  # noqa: E402


DEFAULT_BGA_DIRS = [
    "05-12-09-53-06",
    "05-12-09-58-34",
    "05-12-10-04-05",
    "05-12-10-09-37",
    "05-12-10-15-05",
    "05-12-10-20-36",
    "05-12-10-26-09",
    "05-12-10-31-39",
    "05-12-10-37-10",
    "05-12-10-42-27",
]

DEFAULT_METIS_DIRS = [
    "05-17-22-53-11",
    "05-17-23-18-52",
    "05-17-23-45-02",
    "05-18-00-10-21",
    "05-18-00-36-06",
    "05-18-01-01-12",
    "05-18-01-26-36",
    "05-18-01-52-35",
    "05-18-02-17-18",
    "05-18-02-43-07",
]


@dataclass
class PredictionRow:
    sample_id: int
    fold: int
    label: int
    label_name: str
    site: str
    bga_prob: float
    bga_pred: int
    bga_correct: bool
    metis_prob: float
    metis_pred: int
    metis_correct: bool
    group: str
    seq_within: float
    seq_between: float
    seq_ratio: float
    metis_within: float
    metis_between: float
    metis_ratio: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare sample-level ALTER+BGA and ALTER+BGA+METIS predictions, "
            "then plot disagreement heatmaps for control and disease samples."
        )
    )
    parser.add_argument(
        "--bundle_path",
        default="/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock.npy",
        help="ABIDE bundle containing timeseires, corr, label, and site.",
    )
    parser.add_argument(
        "--fold_dir",
        default="/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_label_stratified_10fold_seed42",
        help="Directory containing fold_00.npz ... fold_09.npz.",
    )
    parser.add_argument(
        "--result_root",
        default="/home/user/ankit/Brain_graph1/ALTER/result",
        help="Directory containing model result folders.",
    )
    parser.add_argument(
        "--bga_result_dirs",
        nargs=10,
        default=DEFAULT_BGA_DIRS,
        help="10 ALTER+BGA result folders in fold_00 ... fold_09 order.",
    )
    parser.add_argument(
        "--metis_result_dirs",
        nargs=10,
        default=DEFAULT_METIS_DIRS,
        help="10 ALTER+BGA+METIS result folders in fold_00 ... fold_09 order.",
    )
    parser.add_argument(
        "--metis_cluster_dir",
        default="/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_label_stratified_10fold_seed42/metis_patch16_top12",
        help="Directory containing fold_00_clusters.npz ... fold_09_clusters.npz.",
    )
    parser.add_argument("--patch_size", type=int, default=16, help="Sequential BGA patch size.")
    parser.add_argument("--bga_dropout", type=float, default=0.1)
    parser.add_argument("--bga_use_patch_attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device.",
    )
    parser.add_argument(
        "--output_dir",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison",
        help="Directory for CSV and heatmap outputs.",
    )
    parser.add_argument(
        "--max_samples_per_group",
        type=int,
        default=12,
        help="Max individual heatmaps per disagreement group. Use 0 for all samples.",
    )
    parser.add_argument(
        "--vmax",
        type=float,
        default=0.8,
        help="Absolute color limit for correlation heatmaps.",
    )
    return parser.parse_args()


def load_bundle(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    loaded = np.load(path, allow_pickle=True)
    bundle = loaded.item() if isinstance(loaded, np.ndarray) and loaded.shape == () else loaded
    if not isinstance(bundle, dict):
        raise ValueError(f"Expected dict bundle at {path}")
    time_series = bundle["timeseires"].astype(np.float32)
    corr = bundle["corr"].astype(np.float32)
    labels = bundle["label"].astype(int)
    site = bundle.get("site", np.array([""] * len(labels))).astype(str)
    mean = float(np.mean(time_series))
    std = float(np.std(time_series))
    time_series = (time_series - mean) / (std + 1e-8)
    return time_series, corr, labels, site


def resolve_dirs(result_root: Path, dirs: Sequence[str]) -> List[Path]:
    resolved = []
    for item in dirs:
        path = Path(item)
        if not path.is_absolute():
            path = result_root / path
        if not (path / "best_model.pt").exists():
            raise FileNotFoundError(f"Missing best_model.pt in {path}")
        resolved.append(path)
    return resolved


def make_config(
    node_count: int,
    time_count: int,
    device: str,
    use_bga: bool,
    patch_size: int,
    use_patch_attn: bool,
    dropout: float,
    cluster_file: str | None,
):
    return OmegaConf.create(
        {
            "device": device,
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
                "use_bga": use_bga,
                "bga_patch_size": patch_size,
                "bga_use_patch_attn": use_patch_attn,
                "bga_dropout": dropout,
                "bga_cluster_file": cluster_file,
                "bga_residual_gate": False,
                "bga_gate_init": 0.25,
                "bga_gate_type": "global",
            },
        }
    )


def load_model(
    checkpoint_path: Path,
    node_count: int,
    time_count: int,
    device: torch.device,
    patch_size: int,
    use_patch_attn: bool,
    dropout: float,
    cluster_file: str | None,
):
    cfg = make_config(
        node_count=node_count,
        time_count=time_count,
        device=str(device),
        use_bga=True,
        patch_size=patch_size,
        use_patch_attn=use_patch_attn,
        dropout=dropout,
        cluster_file=cluster_file,
    )
    model = model_factory(cfg)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict_probs(
    model,
    time_series: np.ndarray,
    corr: np.ndarray,
    sample_ids: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    probs: List[np.ndarray] = []
    for start in range(0, len(sample_ids), batch_size):
        ids = sample_ids[start : start + batch_size]
        ts = torch.from_numpy(time_series[ids]).float().to(device)
        node_feature = torch.from_numpy(corr[ids]).float().to(device)
        logits = model(ts, node_feature)
        probs.append(F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())
    return np.concatenate(probs)


def sequential_clusters(num_nodes: int, patch_size: int) -> List[np.ndarray]:
    return [
        np.arange(start, min(start + patch_size, num_nodes), dtype=int)
        for start in range(0, num_nodes, patch_size)
    ]


def load_clusters(path: Path) -> List[np.ndarray]:
    arr = np.load(path, allow_pickle=True)
    if "cluster_index" in arr and "cluster_mask" in arr:
        idx = arr["cluster_index"]
        mask = arr["cluster_mask"].astype(bool)
        return [idx[i][mask[i]].astype(int) for i in range(idx.shape[0])]
    if "cluster_ids" in arr:
        cluster_ids = arr["cluster_ids"].astype(int)
        return [np.where(cluster_ids == cid)[0] for cid in sorted(np.unique(cluster_ids))]
    raise ValueError(f"Cluster file lacks cluster_index/cluster_mask or cluster_ids: {path}")


def order_and_bounds(clusters: List[np.ndarray]) -> Tuple[np.ndarray, List[int]]:
    order = np.concatenate(clusters)
    bounds = []
    running = 0
    for cluster in clusters[:-1]:
        running += len(cluster)
        bounds.append(running)
    return order, bounds


def block_stats(mat: np.ndarray, clusters: List[np.ndarray]) -> Tuple[float, float, float]:
    within = []
    between = []
    for i, ci in enumerate(clusters):
        sub = mat[np.ix_(ci, ci)]
        if len(ci) > 1:
            within.append(np.abs(sub[~np.eye(len(ci), dtype=bool)]))
        for j, cj in enumerate(clusters):
            if j <= i:
                continue
            between.append(np.abs(mat[np.ix_(ci, cj)]).ravel())
    within_mean = float(np.concatenate(within).mean()) if within else 0.0
    between_mean = float(np.concatenate(between).mean()) if between else 0.0
    return within_mean, between_mean, within_mean / (between_mean + 1e-8)


def group_name(label: int, bga_correct: bool, metis_correct: bool) -> str:
    label_prefix = "control" if label == 0 else "disease"
    if bga_correct and not metis_correct:
        return f"{label_prefix}_bga_correct_metis_wrong"
    if metis_correct and not bga_correct:
        return f"{label_prefix}_metis_correct_bga_wrong"
    if bga_correct and metis_correct:
        return f"{label_prefix}_both_correct"
    return f"{label_prefix}_both_wrong"


def write_sample_csv(path: Path, rows: Sequence[PredictionRow]) -> None:
    fieldnames = list(PredictionRow.__dataclass_fields__.keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def mean_or_nan(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def write_group_summary(path: Path, rows: Sequence[PredictionRow]) -> None:
    groups = sorted({row.group for row in rows})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "count",
                "mean_bga_prob",
                "mean_metis_prob",
                "mean_abs_prob_delta",
                "mean_seq_ratio",
                "mean_metis_ratio",
                "mean_ratio_delta_metis_minus_seq",
                "biology_pattern_hint",
            ],
        )
        writer.writeheader()
        for group in groups:
            subset = [row for row in rows if row.group == group]
            mean_seq_ratio = mean_or_nan(row.seq_ratio for row in subset)
            mean_metis_ratio = mean_or_nan(row.metis_ratio for row in subset)
            hint = (
                "METIS blocks look less cohesive than sequential blocks"
                if mean_metis_ratio < mean_seq_ratio
                else "METIS blocks are cohesive but may not match disease signal"
            )
            writer.writerow(
                {
                    "group": group,
                    "count": len(subset),
                    "mean_bga_prob": mean_or_nan(row.bga_prob for row in subset),
                    "mean_metis_prob": mean_or_nan(row.metis_prob for row in subset),
                    "mean_abs_prob_delta": mean_or_nan(
                        abs(row.bga_prob - row.metis_prob) for row in subset
                    ),
                    "mean_seq_ratio": mean_seq_ratio,
                    "mean_metis_ratio": mean_metis_ratio,
                    "mean_ratio_delta_metis_minus_seq": mean_metis_ratio - mean_seq_ratio,
                    "biology_pattern_hint": hint,
                }
            )


def draw_boundaries(ax, bounds: Sequence[int]) -> None:
    for bound in bounds:
        ax.axhline(bound - 0.5, color="black", linewidth=0.35, alpha=0.5)
        ax.axvline(bound - 0.5, color="black", linewidth=0.35, alpha=0.5)


def plot_ordered_heatmap(ax, mat: np.ndarray, clusters: List[np.ndarray], title: str, vmax: float):
    order, bounds = order_and_bounds(clusters)
    ordered = mat[np.ix_(order, order)]
    image = ax.imshow(ordered, cmap="coolwarm", vmin=-vmax, vmax=vmax, interpolation="nearest")
    draw_boundaries(ax, bounds)
    within, between, ratio = block_stats(mat, clusters)
    ax.set_title(f"{title}\nwithin={within:.3f}, between={between:.3f}, ratio={ratio:.2f}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return image


def disagreement_groups(rows: Sequence[PredictionRow]) -> Dict[str, List[PredictionRow]]:
    wanted = [
        "control_bga_correct_metis_wrong",
        "control_metis_correct_bga_wrong",
        "disease_bga_correct_metis_wrong",
        "disease_metis_correct_bga_wrong",
    ]
    return {group: [row for row in rows if row.group == group] for group in wanted}


def plot_group_means(
    path: Path,
    corr: np.ndarray,
    rows: Sequence[PredictionRow],
    seq_clusters: List[np.ndarray],
    metis_clusters: List[np.ndarray],
    vmax: float,
) -> None:
    groups = disagreement_groups(rows)
    fig, axes = plt.subplots(4, 2, figsize=(11, 18), constrained_layout=True)
    last_image = None
    for row_idx, (group, subset) in enumerate(groups.items()):
        if subset:
            mat = corr[[row.sample_id for row in subset]].mean(axis=0)
            group_title = group.replace("_", " ")
        else:
            mat = np.zeros_like(corr[0])
            group_title = f"{group.replace('_', ' ')} (no samples)"
        last_image = plot_ordered_heatmap(
            axes[row_idx, 0],
            mat,
            seq_clusters,
            f"{group_title}\nALTER+BGA order, n={len(subset)}",
            vmax,
        )
        last_image = plot_ordered_heatmap(
            axes[row_idx, 1],
            mat,
            metis_clusters,
            f"{group_title}\nALTER+BGA+METIS order, n={len(subset)}",
            vmax,
        )
    if last_image is not None:
        fig.colorbar(last_image, ax=axes.ravel().tolist(), shrink=0.7, label="Mean functional connectivity")
    fig.suptitle(
        "Sample groups where ALTER+BGA and ALTER+BGA+METIS disagree",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_individual_pdf(
    path: Path,
    corr: np.ndarray,
    rows: Sequence[PredictionRow],
    seq_clusters: List[np.ndarray],
    metis_by_fold: Dict[int, List[np.ndarray]],
    vmax: float,
    max_samples_per_group: int,
) -> None:
    groups = disagreement_groups(rows)
    with PdfPages(path) as pdf:
        for group, subset in groups.items():
            chosen = subset if max_samples_per_group == 0 else subset[:max_samples_per_group]
            if not chosen:
                fig, ax = plt.subplots(figsize=(8, 2))
                ax.axis("off")
                ax.text(0.5, 0.5, f"No samples in {group}", ha="center", va="center")
                pdf.savefig(fig)
                plt.close(fig)
                continue
            for row in chosen:
                mat = corr[row.sample_id]
                fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
                title = (
                    f"{group.replace('_', ' ')} | sample={row.sample_id}, fold={row.fold}, "
                    f"label={row.label_name}, site={row.site}\n"
                    f"BGA prob={row.bga_prob:.3f}, pred={row.bga_pred}, correct={row.bga_correct}; "
                    f"METIS prob={row.metis_prob:.3f}, pred={row.metis_pred}, correct={row.metis_correct}"
                )
                image = plot_ordered_heatmap(axes[0], mat, seq_clusters, "ALTER+BGA sequential patches", vmax)
                image = plot_ordered_heatmap(
                    axes[1],
                    mat,
                    metis_by_fold[row.fold],
                    "ALTER+BGA+METIS fold clusters",
                    vmax,
                )
                fig.suptitle(title, fontsize=10, fontweight="bold")
                fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.75, label="Functional connectivity")
                pdf.savefig(fig)
                plt.close(fig)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    time_series, corr, labels, sites = load_bundle(Path(args.bundle_path))
    node_count = corr.shape[1]
    time_count = time_series.shape[2]
    seq_clusters = sequential_clusters(node_count, args.patch_size)
    device = choose_device(args.device)

    bga_dirs = resolve_dirs(Path(args.result_root), args.bga_result_dirs)
    metis_dirs = resolve_dirs(Path(args.result_root), args.metis_result_dirs)

    rows: List[PredictionRow] = []
    metis_by_fold: Dict[int, List[np.ndarray]] = {}

    for fold in range(10):
        fold_path = Path(args.fold_dir) / f"fold_{fold:02d}.npz"
        split = np.load(fold_path, allow_pickle=True)
        test_idx = split["test_idx"].astype(int)
        cluster_file = Path(args.metis_cluster_dir) / f"fold_{fold:02d}_clusters.npz"
        metis_clusters = load_clusters(cluster_file)
        metis_by_fold[fold] = metis_clusters

        bga_model = load_model(
            bga_dirs[fold] / "best_model.pt",
            node_count,
            time_count,
            device,
            args.patch_size,
            args.bga_use_patch_attn,
            args.bga_dropout,
            cluster_file=None,
        )
        bga_probs = predict_probs(
            bga_model, time_series, corr, test_idx, args.batch_size, device
        )
        del bga_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        metis_model = load_model(
            metis_dirs[fold] / "best_model.pt",
            node_count,
            time_count,
            device,
            args.patch_size,
            args.bga_use_patch_attn,
            args.bga_dropout,
            cluster_file=str(cluster_file),
        )
        metis_probs = predict_probs(
            metis_model, time_series, corr, test_idx, args.batch_size, device
        )
        del metis_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for sid, bga_prob, metis_prob in zip(test_idx, bga_probs, metis_probs):
            label = int(labels[sid])
            bga_pred = int(bga_prob >= 0.5)
            metis_pred = int(metis_prob >= 0.5)
            seq_within, seq_between, seq_ratio = block_stats(corr[sid], seq_clusters)
            metis_within, metis_between, metis_ratio = block_stats(corr[sid], metis_clusters)
            rows.append(
                PredictionRow(
                    sample_id=int(sid),
                    fold=fold,
                    label=label,
                    label_name="control" if label == 0 else "disease",
                    site=str(sites[sid]),
                    bga_prob=float(bga_prob),
                    bga_pred=bga_pred,
                    bga_correct=bga_pred == label,
                    metis_prob=float(metis_prob),
                    metis_pred=metis_pred,
                    metis_correct=metis_pred == label,
                    group=group_name(label, bga_pred == label, metis_pred == label),
                    seq_within=seq_within,
                    seq_between=seq_between,
                    seq_ratio=seq_ratio,
                    metis_within=metis_within,
                    metis_between=metis_between,
                    metis_ratio=metis_ratio,
                )
            )
        print(f"Processed fold {fold:02d}: {len(test_idx)} test samples")

    rows.sort(key=lambda row: (row.fold, row.sample_id))

    sample_csv = output_dir / "sample_prediction_comparison.csv"
    summary_csv = output_dir / "group_summary.csv"
    mean_heatmap = output_dir / "disagreement_group_mean_heatmaps.png"
    individual_pdf = output_dir / "disagreement_individual_heatmaps.pdf"

    write_sample_csv(sample_csv, rows)
    write_group_summary(summary_csv, rows)
    plot_group_means(mean_heatmap, corr, rows, seq_clusters, metis_by_fold[0], args.vmax)
    plot_individual_pdf(
        individual_pdf,
        corr,
        rows,
        seq_clusters,
        metis_by_fold,
        args.vmax,
        args.max_samples_per_group,
    )

    groups = disagreement_groups(rows)
    print("\nDisagreement counts:")
    for group, subset in groups.items():
        print(f"  {group}: {len(subset)}")
    print(f"\nSaved sample CSV: {sample_csv}")
    print(f"Saved group summary CSV: {summary_csv}")
    print(f"Saved mean heatmap PNG: {mean_heatmap}")
    print(f"Saved individual heatmap PDF: {individual_pdf}")


if __name__ == "__main__":
    main()
