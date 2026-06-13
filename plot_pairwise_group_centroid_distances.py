#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


GROUPS = {
    "control": [
        ("control_bga_correct_metis_wrong", "BGA correct\nMETIS wrong"),
        ("control_metis_correct_bga_wrong", "METIS correct\nBGA wrong"),
        ("control_both_correct", "Both\ncorrect"),
        ("control_both_wrong", "Both\nwrong"),
    ],
    "disease": [
        ("disease_bga_correct_metis_wrong", "BGA correct\nMETIS wrong"),
        ("disease_metis_correct_bga_wrong", "METIS correct\nBGA wrong"),
        ("disease_both_correct", "Both\ncorrect"),
        ("disease_both_wrong", "Both\nwrong"),
    ],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pairwise centroid distances among behavior groups for control and disease."
    )
    parser.add_argument(
        "--feature_npz",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/graph_features/graph_features_bga_vs_metis.npz",
    )
    parser.add_argument(
        "--index_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/graph_features/graph_feature_index.csv",
    )
    parser.add_argument(
        "--output_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/graph_features/pairwise_group_centroid_distances.csv",
    )
    parser.add_argument(
        "--output_plot",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/graph_features/pairwise_group_centroid_distances.png",
    )
    return parser.parse_args()


def load_index(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def centroid(features: np.ndarray, records: List[Dict[str, str]], group: str) -> Tuple[np.ndarray, int]:
    idx = [int(row["bga_feature_row"]) for row in records if row["group"] == group]
    if not idx:
        raise ValueError(f"No samples found for group: {group}")
    return features[idx].mean(axis=0), len(idx)


def pairwise_matrix(
    features: np.ndarray, records: List[Dict[str, str]], label_type: str
) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    groups = GROUPS[label_type]
    centroids = {}
    counts = {}
    labels = []
    for group_key, label in groups:
        centroids[group_key], counts[group_key] = centroid(features, records, group_key)
        labels.append(label)

    matrix = np.zeros((len(groups), len(groups)), dtype=float)
    for i, (group_i, _) in enumerate(groups):
        for j, (group_j, _) in enumerate(groups):
            matrix[i, j] = float(np.linalg.norm(centroids[group_i] - centroids[group_j]))
    return matrix, labels, counts


def write_long_csv(
    path: Path,
    matrices: Dict[Tuple[str, str], Tuple[np.ndarray, List[str], Dict[str, int]]],
) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "label_type",
                "model",
                "group_a",
                "group_b",
                "count_a",
                "count_b",
                "centroid_distance",
            ]
        )
        for (label_type, model), (matrix, _, counts) in matrices.items():
            group_keys = [group_key for group_key, _ in GROUPS[label_type]]
            for i, group_a in enumerate(group_keys):
                for j, group_b in enumerate(group_keys):
                    writer.writerow(
                        [
                            label_type,
                            model,
                            group_a,
                            group_b,
                            counts[group_a],
                            counts[group_b],
                            f"{matrix[i, j]:.6f}",
                        ]
                    )


def draw_heatmap(ax, matrix: np.ndarray, labels: List[str], title: str, vmax: float):
    image = ax.imshow(matrix, cmap="magma", vmin=0.0, vmax=vmax)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > vmax * 0.45 else "black",
                fontsize=8,
            )
    return image


def plot_matrices(
    path: Path,
    matrices: Dict[Tuple[str, str], Tuple[np.ndarray, List[str], Dict[str, int]]],
) -> None:
    vmax = max(float(matrix.max()) for matrix, _, _ in matrices.values())
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)

    layout = [
        ("control", "ALTER+BGA", axes[0, 0]),
        ("control", "ALTER+BGA+METIS", axes[0, 1]),
        ("disease", "ALTER+BGA", axes[1, 0]),
        ("disease", "ALTER+BGA+METIS", axes[1, 1]),
    ]
    last_image = None
    for label_type, model, ax in layout:
        matrix, labels, counts = matrices[(label_type, model)]
        labels_with_n = []
        group_keys = [group_key for group_key, _ in GROUPS[label_type]]
        for label, group_key in zip(labels, group_keys):
            labels_with_n.append(f"{label}\nn={counts[group_key]}")
        last_image = draw_heatmap(
            ax,
            matrix,
            labels_with_n,
            f"{label_type.capitalize()} | {model}",
            vmax,
        )

    if last_image is not None:
        fig.colorbar(last_image, ax=axes.ravel().tolist(), shrink=0.75, label="Centroid distance")
    fig.suptitle(
        "Pairwise graph-feature centroid distances among behavior groups",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    feature_npz = np.load(Path(args.feature_npz), allow_pickle=True)
    bga_features = feature_npz["bga_features"]
    metis_features = feature_npz["metis_features"]
    records = load_index(Path(args.index_csv))

    matrices = {
        ("control", "ALTER+BGA"): pairwise_matrix(bga_features, records, "control"),
        ("control", "ALTER+BGA+METIS"): pairwise_matrix(metis_features, records, "control"),
        ("disease", "ALTER+BGA"): pairwise_matrix(bga_features, records, "disease"),
        ("disease", "ALTER+BGA+METIS"): pairwise_matrix(metis_features, records, "disease"),
    }

    output_csv = Path(args.output_csv)
    output_plot = Path(args.output_plot)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    write_long_csv(output_csv, matrices)
    plot_matrices(output_plot, matrices)
    print(output_csv)
    print(output_plot)


if __name__ == "__main__":
    main()
