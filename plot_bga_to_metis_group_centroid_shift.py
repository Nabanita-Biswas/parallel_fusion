#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


GROUPS = [
    ("control_bga_correct_metis_wrong", "Control\nBGA correct\nMETIS wrong", "#1f77b4"),
    ("control_metis_correct_bga_wrong", "Control\nBGA wrong\nMETIS correct", "#17becf"),
    ("control_both_correct", "Control\nBGA correct\nMETIS correct", "#2ca02c"),
    ("control_both_wrong", "Control\nBGA wrong\nMETIS wrong", "#9467bd"),
    ("disease_bga_correct_metis_wrong", "Disease\nBGA correct\nMETIS wrong", "#d62728"),
    ("disease_metis_correct_bga_wrong", "Disease\nBGA wrong\nMETIS correct", "#ff7f0e"),
    ("disease_both_correct", "Disease\nBGA correct\nMETIS correct", "#8c564b"),
    ("disease_both_wrong", "Disease\nBGA wrong\nMETIS wrong", "#e377c2"),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute centroid shift from ALTER+BGA to ALTER+BGA+METIS for each behavior group."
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
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/graph_features/bga_to_metis_group_centroid_shift.csv",
    )
    parser.add_argument(
        "--output_plot",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/graph_features/bga_to_metis_group_centroid_shift.png",
    )
    return parser.parse_args()


def load_index(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def group_indices(records: List[Dict[str, str]], group: str) -> List[int]:
    return [int(row["bga_feature_row"]) for row in records if row["group"] == group]


def compute_rows(bga_features: np.ndarray, metis_features: np.ndarray, records: List[Dict[str, str]]):
    rows = []
    for group, label, _ in GROUPS:
        idx = group_indices(records, group)
        if not idx:
            continue
        bga_centroid = bga_features[idx].mean(axis=0)
        metis_centroid = metis_features[idx].mean(axis=0)
        sample_shift = np.linalg.norm(metis_features[idx] - bga_features[idx], axis=1)
        rows.append(
            {
                "group": group,
                "plot_label": label.replace("\n", " | "),
                "label_type": "control" if group.startswith("control") else "disease",
                "count": len(idx),
                "bga_to_metis_centroid_distance": float(np.linalg.norm(metis_centroid - bga_centroid)),
                "mean_sample_bga_to_metis_shift": float(sample_shift.mean()),
                "std_sample_bga_to_metis_shift": float(sample_shift.std()),
            }
        )
    return rows


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "group",
        "plot_label",
        "label_type",
        "count",
        "bga_to_metis_centroid_distance",
        "mean_sample_bga_to_metis_shift",
        "std_sample_bga_to_metis_shift",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "bga_to_metis_centroid_distance": f"{row['bga_to_metis_centroid_distance']:.6f}",
                    "mean_sample_bga_to_metis_shift": f"{row['mean_sample_bga_to_metis_shift']:.6f}",
                    "std_sample_bga_to_metis_shift": f"{row['std_sample_bga_to_metis_shift']:.6f}",
                }
            )


def plot_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    label_by_group = {group: label for group, label, _ in GROUPS}
    color_by_group = {group: color for group, _, color in GROUPS}
    groups = [group for group, _, _ in GROUPS if any(row["group"] == group for row in rows)]
    values = [
        next(row["bga_to_metis_centroid_distance"] for row in rows if row["group"] == group)
        for group in groups
    ]
    counts = [next(row["count"] for row in rows if row["group"] == group) for group in groups]
    colors = [color_by_group[group] for group in groups]

    fig, ax = plt.subplots(figsize=(14, 6.5), constrained_layout=True)
    bars = ax.bar(np.arange(len(groups)), values, color=colors, edgecolor="black", linewidth=0.7)
    for bar, value, count in zip(bars, values, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.35,
            f"{value:.2f}\nn={count}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([label_by_group[group] for group in groups], fontsize=8)
    ax.set_ylabel("Distance between ALTER+BGA centroid and ALTER+BGA+METIS centroid")
    ax.set_title("BGA to METIS graph-feature centroid shift for each behavior pattern")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    feature_data = np.load(Path(args.feature_npz), allow_pickle=True)
    bga_features = feature_data["bga_features"]
    metis_features = feature_data["metis_features"]
    records = load_index(Path(args.index_csv))

    rows = compute_rows(bga_features, metis_features, records)
    output_csv = Path(args.output_csv)
    output_plot = Path(args.output_plot)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output_csv, rows)
    plot_rows(output_plot, rows)
    print(output_csv)
    print(output_plot)


if __name__ == "__main__":
    main()
