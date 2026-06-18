#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser(
        description="Plot heatmaps comparing sequential BGA patches and METIS BGA clusters."
    )
    ap.add_argument(
        "--bundle_path",
        default="/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock.npy",
        help="Path to ABIDE bundle containing corr and label.",
    )
    ap.add_argument(
        "--cluster_file",
        default="/home/user/ankit/Brain_graph1/common_splits/Craddock/craddock_metis_clusters_k13.npz",
        help="METIS cluster file with cluster_index/cluster_mask.",
    )
    ap.add_argument("--patch_size", type=int, default=16, help="Sequential BGA patch size.")
    ap.add_argument(
        "--sample_ids",
        default="0,1",
        help="Comma-separated subject indices to plot. Use one control and one ASD if possible.",
    )
    ap.add_argument(
        "--output",
        default="/home/user/ankit/Brain_graph1/ALTER/alter_bga_vs_metis_heatmaps.png",
        help="Output image path. Use .png or .pdf.",
    )
    ap.add_argument(
        "--vmax",
        type=float,
        default=0.8,
        help="Absolute color limit for correlation heatmap.",
    )
    return ap.parse_args()


def load_bundle(path: Path):
    loaded = np.load(path, allow_pickle=True)
    if isinstance(loaded, np.ndarray) and loaded.shape == ():
        bundle = loaded.item()
    else:
        bundle = loaded
    if not isinstance(bundle, dict):
        raise ValueError(f"Expected dict bundle at {path}")
    return bundle["corr"], bundle["label"].astype(int), bundle.get("site", None)


def sequential_clusters(num_nodes: int, patch_size: int) -> List[np.ndarray]:
    return [
        np.arange(start, min(start + patch_size, num_nodes), dtype=int)
        for start in range(0, num_nodes, patch_size)
    ]


def load_metis_clusters(path: Path) -> List[np.ndarray]:
    arr = np.load(path, allow_pickle=True)
    if "cluster_index" in arr and "cluster_mask" in arr:
        idx = arr["cluster_index"]
        mask = arr["cluster_mask"].astype(bool)
        return [idx[i][mask[i]].astype(int) for i in range(idx.shape[0])]
    if "cluster_ids" in arr:
        cluster_ids = arr["cluster_ids"].astype(int)
        return [np.where(cluster_ids == cid)[0] for cid in sorted(np.unique(cluster_ids))]
    raise ValueError("Cluster file must contain cluster_index/cluster_mask or cluster_ids")


def order_and_bounds(clusters: List[np.ndarray]) -> Tuple[np.ndarray, List[int]]:
    order = np.concatenate(clusters)
    bounds = []
    running = 0
    for c in clusters[:-1]:
        running += len(c)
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
    ratio = within_mean / (between_mean + 1e-8)
    return within_mean, between_mean, ratio


def draw_boundaries(ax, bounds):
    for b in bounds:
        ax.axhline(b - 0.5, color="black", linewidth=0.45, alpha=0.55)
        ax.axvline(b - 0.5, color="black", linewidth=0.45, alpha=0.55)


def plot_one(ax, mat, clusters, title, vmax):
    order, bounds = order_and_bounds(clusters)
    ordered = mat[np.ix_(order, order)]
    im = ax.imshow(ordered, cmap="coolwarm", vmin=-vmax, vmax=vmax, interpolation="nearest")
    draw_boundaries(ax, bounds)
    within, between, ratio = block_stats(mat, clusters)
    ax.set_title(f"{title}\nwithin={within:.3f}, between={between:.3f}, ratio={ratio:.2f}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def parse_sample_ids(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def main():
    args = parse_args()
    corr, labels, site = load_bundle(Path(args.bundle_path))
    num_nodes = corr.shape[1]
    sample_ids = parse_sample_ids(args.sample_ids)
    seq_clusters = sequential_clusters(num_nodes, args.patch_size)
    metis_clusters = load_metis_clusters(Path(args.cluster_file))

    fig, axes = plt.subplots(
        len(sample_ids),
        2,
        figsize=(11, max(4.4, 4.0 * len(sample_ids))),
        constrained_layout=True,
    )
    if len(sample_ids) == 1:
        axes = np.array([axes])

    last_im = None
    for row, sid in enumerate(sample_ids):
        mat = corr[sid]
        label = labels[sid]
        site_text = f", site={site[sid]}" if site is not None else ""
        last_im = plot_one(
            axes[row, 0],
            mat,
            seq_clusters,
            f"Subject {sid}, label={label}{site_text}\nALTER+BGA sequential patches",
            args.vmax,
        )
        last_im = plot_one(
            axes[row, 1],
            mat,
            metis_clusters,
            f"Subject {sid}, label={label}{site_text}\nALTER+BGA+METIS clusters",
            args.vmax,
        )

    fig.suptitle(
        "Why METIS may not improve: graph-aware blocks can still be weak, mixed, or not disease-aligned",
        fontsize=13,
        fontweight="bold",
    )
    if last_im is not None:
        fig.colorbar(last_im, ax=axes.ravel().tolist(), shrink=0.75, label="Functional connectivity")

    fig.text(
        0.5,
        0.01,
        "Interpretation: METIS changes ROI ordering/grouping for BGA, but if block structure is not clearly stronger "
        "or does not align with ASD/control signal, the final classifier may not improve.",
        ha="center",
        fontsize=9,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(output)


if __name__ == "__main__":
    main()
