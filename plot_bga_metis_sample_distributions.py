#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot all-sample distributions for ALTER+BGA vs ALTER+BGA+METIS."
    )
    parser.add_argument(
        "--sample_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/sample_prediction_comparison.csv",
        help="CSV created by compare_bga_metis_sample_predictions.py.",
    )
    parser.add_argument(
        "--output_dir",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/distributions",
        help="Directory for distribution plots and CSV summaries.",
    )
    return parser.parse_args()


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def as_float(rows: List[Dict[str, str]], key: str) -> np.ndarray:
    return np.array([float(row[key]) for row in rows], dtype=float)


def as_int(rows: List[Dict[str, str]], key: str) -> np.ndarray:
    return np.array([int(row[key]) for row in rows], dtype=int)


def bool_value(text: str) -> bool:
    return text.lower() == "true"


def write_counts(path: Path, counts: Counter) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "count"])
        for key, count in counts.most_common():
            writer.writerow([key, count])


def write_group_stats(path: Path, rows: List[Dict[str, str]]) -> None:
    groups = sorted({row["group"] for row in rows})
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "count",
                "mean_bga_prob",
                "mean_metis_prob",
                "mean_prob_delta_metis_minus_bga",
                "mean_seq_ratio",
                "mean_metis_ratio",
                "mean_ratio_delta_metis_minus_seq",
            ]
        )
        for group in groups:
            subset = [row for row in rows if row["group"] == group]
            bga = as_float(subset, "bga_prob")
            metis = as_float(subset, "metis_prob")
            seq_ratio = as_float(subset, "seq_ratio")
            metis_ratio = as_float(subset, "metis_ratio")
            writer.writerow(
                [
                    group,
                    len(subset),
                    f"{bga.mean():.6f}",
                    f"{metis.mean():.6f}",
                    f"{(metis - bga).mean():.6f}",
                    f"{seq_ratio.mean():.6f}",
                    f"{metis_ratio.mean():.6f}",
                    f"{(metis_ratio - seq_ratio).mean():.6f}",
                ]
            )


def plot_group_counts(rows: List[Dict[str, str]], output: Path) -> None:
    counts = Counter(row["group"] for row in rows)
    groups = list(counts.keys())
    values = [counts[group] for group in groups]

    fig, ax = plt.subplots(figsize=(13, 6))
    colors = ["#3f6f8f" if "control" in group else "#b7634d" for group in groups]
    ax.bar(range(len(groups)), values, color=colors)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([group.replace("_", "\n") for group in groups], rotation=0, fontsize=8)
    ax.set_ylabel("Number of samples")
    ax.set_title("All-sample correctness distribution: ALTER+BGA vs ALTER+BGA+METIS")
    for i, value in enumerate(values):
        ax.text(i, value + 2, str(value), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_probability_distributions(rows: List[Dict[str, str]], output: Path) -> None:
    labels = as_int(rows, "label")
    bga = as_float(rows, "bga_prob")
    metis = as_float(rows, "metis_prob")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    bins = np.linspace(0.0, 1.0, 22)
    for label, label_name, color in [(0, "control", "#3f6f8f"), (1, "disease", "#b7634d")]:
        mask = labels == label
        axes[label, 0].hist(bga[mask], bins=bins, color=color, alpha=0.75)
        axes[label, 0].axvline(0.5, color="black", linestyle="--", linewidth=1)
        axes[label, 0].set_title(f"ALTER+BGA probability distribution: {label_name}")
        axes[label, 0].set_xlabel("Predicted disease probability")
        axes[label, 0].set_ylabel("Samples")

        axes[label, 1].hist(metis[mask], bins=bins, color=color, alpha=0.75)
        axes[label, 1].axvline(0.5, color="black", linestyle="--", linewidth=1)
        axes[label, 1].set_title(f"ALTER+BGA+METIS probability distribution: {label_name}")
        axes[label, 1].set_xlabel("Predicted disease probability")
        axes[label, 1].set_ylabel("Samples")

    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_probability_shift(rows: List[Dict[str, str]], output: Path) -> None:
    labels = as_int(rows, "label")
    bga = as_float(rows, "bga_prob")
    metis = as_float(rows, "metis_prob")
    delta = metis - bga

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    bins = np.linspace(-1.0, 1.0, 31)
    for ax, label, label_name, color in [
        (axes[0], 0, "control", "#3f6f8f"),
        (axes[1], 1, "disease", "#b7634d"),
    ]:
        mask = labels == label
        ax.hist(delta[mask], bins=bins, color=color, alpha=0.75)
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"METIS probability shift: {label_name}")
        ax.set_xlabel("METIS disease probability - BGA disease probability")
        ax.set_ylabel("Samples")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_cluster_ratio_distribution(rows: List[Dict[str, str]], output: Path) -> None:
    labels = as_int(rows, "label")
    seq_ratio = as_float(rows, "seq_ratio")
    metis_ratio = as_float(rows, "metis_ratio")
    delta = metis_ratio - seq_ratio

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    bins_ratio = np.linspace(0.6, 1.6, 26)
    bins_delta = np.linspace(-0.2, 0.6, 25)

    axes[0].hist(seq_ratio, bins=bins_ratio, color="#6b7280", alpha=0.8)
    axes[0].set_title("Sequential BGA block cohesion ratio")
    axes[0].set_xlabel("within / between connectivity")
    axes[0].set_ylabel("Samples")

    axes[1].hist(metis_ratio, bins=bins_ratio, color="#4f8a4f", alpha=0.8)
    axes[1].set_title("METIS block cohesion ratio")
    axes[1].set_xlabel("within / between connectivity")
    axes[1].set_ylabel("Samples")

    axes[2].hist(delta[labels == 0], bins=bins_delta, color="#3f6f8f", alpha=0.65, label="control")
    axes[2].hist(delta[labels == 1], bins=bins_delta, color="#b7634d", alpha=0.65, label="disease")
    axes[2].axvline(0.0, color="black", linestyle="--", linewidth=1)
    axes[2].set_title("Cohesion gain from METIS")
    axes[2].set_xlabel("METIS ratio - sequential ratio")
    axes[2].set_ylabel("Samples")
    axes[2].legend()

    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_fold_distribution(rows: List[Dict[str, str]], output: Path) -> None:
    fold_group_counts = defaultdict(Counter)
    for row in rows:
        fold_group_counts[int(row["fold"])][row["group"]] += 1

    groups = sorted({row["group"] for row in rows})
    folds = sorted(fold_group_counts)
    bottom = np.zeros(len(folds))

    fig, ax = plt.subplots(figsize=(13, 6))
    cmap = plt.get_cmap("tab20")
    for i, group in enumerate(groups):
        values = np.array([fold_group_counts[fold][group] for fold in folds])
        ax.bar(folds, values, bottom=bottom, label=group.replace("_", " "), color=cmap(i))
        bottom += values
    ax.set_xlabel("Fold")
    ax.set_ylabel("Samples")
    ax.set_title("Correctness-group distribution across 10 folds")
    ax.set_xticks(folds)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(Path(args.sample_csv))
    group_counts = Counter(row["group"] for row in rows)
    label_counts = Counter(row["label_name"] for row in rows)

    write_counts(output_dir / "group_counts.csv", group_counts)
    write_counts(output_dir / "label_counts.csv", label_counts)
    write_group_stats(output_dir / "group_distribution_stats.csv", rows)

    plot_group_counts(rows, output_dir / "group_counts.png")
    plot_probability_distributions(rows, output_dir / "probability_distributions.png")
    plot_probability_shift(rows, output_dir / "metis_probability_shift.png")
    plot_cluster_ratio_distribution(rows, output_dir / "cluster_ratio_distributions.png")
    plot_fold_distribution(rows, output_dir / "fold_group_distribution.png")

    print(f"Samples analyzed: {len(rows)}")
    print(f"Saved distributions to: {output_dir}")
    print("Main files:")
    print(f"  {output_dir / 'group_counts.png'}")
    print(f"  {output_dir / 'probability_distributions.png'}")
    print(f"  {output_dir / 'metis_probability_shift.png'}")
    print(f"  {output_dir / 'cluster_ratio_distributions.png'}")
    print(f"  {output_dir / 'fold_group_distribution.png'}")
    print(f"  {output_dir / 'group_distribution_stats.csv'}")


if __name__ == "__main__":
    main()
