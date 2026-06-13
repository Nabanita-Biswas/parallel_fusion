#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot graph-feature centroid distances to control and disease centroids."
    )
    parser.add_argument(
        "--csv",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/graph_features/graph_feature_centroid_distances.csv",
    )
    parser.add_argument(
        "--output",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/graph_features/graph_feature_centroid_distances.png",
    )
    return parser.parse_args()


def read_rows(path: Path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["count"] = int(row["count"])
        row["distance_to_control_centroid"] = float(row["distance_to_control_centroid"])
        row["distance_to_disease_centroid"] = float(row["distance_to_disease_centroid"])
        row["signed_distance"] = (
            row["distance_to_control_centroid"] - row["distance_to_disease_centroid"]
        )
    return rows


def group_order(rows):
    preferred = [
        "control_bga_correct_metis_wrong",
        "disease_bga_correct_metis_wrong",
        "control_metis_correct_bga_wrong",
        "disease_metis_correct_bga_wrong",
        "control_both_correct",
        "disease_both_correct",
        "control_both_wrong",
        "disease_both_wrong",
    ]
    present = {row["group"] for row in rows}
    return [group for group in preferred if group in present]


def requested_group_order(rows):
    preferred = [
        "control_bga_correct_metis_wrong",
        "control_metis_correct_bga_wrong",
        "control_both_correct",
        "control_both_wrong",
        "disease_bga_correct_metis_wrong",
        "disease_metis_correct_bga_wrong",
        "disease_both_correct",
        "disease_both_wrong",
    ]
    present = {row["group"] for row in rows}
    return [group for group in preferred if group in present]


def short_group_name(group: str) -> str:
    return (
        group.replace("control_", "C: ")
        .replace("disease_", "D: ")
        .replace("_", "\n")
        .replace("bga", "BGA")
        .replace("metis", "METIS")
    )


GROUP_COLORS = {
    "control_bga_correct_metis_wrong": "#1f77b4",
    "control_metis_correct_bga_wrong": "#17becf",
    "control_both_correct": "#2ca02c",
    "control_both_wrong": "#9467bd",
    "disease_bga_correct_metis_wrong": "#d62728",
    "disease_metis_correct_bga_wrong": "#ff7f0e",
    "disease_both_correct": "#8c564b",
    "disease_both_wrong": "#e377c2",
}


def plot_signed_distance(rows, output: Path):
    groups = group_order(rows)
    by_model = {
        model: {row["group"]: row for row in rows if row["model"] == model}
        for model in sorted({row["model"] for row in rows})
    }
    models = ["ALTER+BGA", "ALTER+BGA+METIS"]
    x = np.arange(len(groups))
    width = 0.36

    fig, ax = plt.subplots(figsize=(15, 6.5), constrained_layout=True)
    colors = {"ALTER+BGA": "#4c78a8", "ALTER+BGA+METIS": "#f58518"}

    for offset, model in [(-width / 2, models[0]), (width / 2, models[1])]:
        values = [by_model[model][group]["signed_distance"] for group in groups]
        bars = ax.bar(x + offset, values, width=width, label=model, color=colors[model], alpha=0.88)
        for bar, value in zip(bars, values):
            side = "D" if value > 0 else "C"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.12 if value >= 0 else -0.12),
                side,
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=9,
                fontweight="bold",
            )

    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([short_group_name(group) for group in groups], fontsize=8)
    ax.set_ylabel("Distance to control centroid - distance to disease centroid")
    ax.set_title("Graph-feature centroid side by group")
    ax.legend()
    ax.text(
        0.01,
        0.98,
        "Below 0 = closer to control centroid\nAbove 0 = closer to disease centroid",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_mod_distance(rows, output: Path):
    groups = group_order(rows)
    by_model = {
        model: {row["group"]: row for row in rows if row["model"] == model}
        for model in sorted({row["model"] for row in rows})
    }
    models = ["ALTER+BGA", "ALTER+BGA+METIS"]
    x = np.arange(len(groups))
    width = 0.36

    fig, ax = plt.subplots(figsize=(15, 6.5), constrained_layout=True)
    colors = {"ALTER+BGA": "#4c78a8", "ALTER+BGA+METIS": "#f58518"}

    for offset, model in [(-width / 2, models[0]), (width / 2, models[1])]:
        values = [abs(by_model[model][group]["signed_distance"]) for group in groups]
        bars = ax.bar(x + offset, values, width=width, label=model, color=colors[model], alpha=0.88)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.04,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([short_group_name(group) for group in groups], fontsize=8)
    ax.set_ylabel("|distance to control centroid - distance to disease centroid|")
    ax.set_title("Graph-feature centroid separation strength by group")
    ax.legend()
    ax.text(
        0.01,
        0.98,
        "Higher = group centroid is more strongly on one class side\nLower = group is near the control/disease boundary",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_distance_pairs(rows, output: Path):
    groups = group_order(rows)
    models = ["ALTER+BGA", "ALTER+BGA+METIS"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True, sharey=True)
    for ax, model in zip(axes, models):
        subset = {row["group"]: row for row in rows if row["model"] == model}
        y = np.arange(len(groups))
        control_dist = [subset[group]["distance_to_control_centroid"] for group in groups]
        disease_dist = [subset[group]["distance_to_disease_centroid"] for group in groups]
        ax.scatter(control_dist, y, color="#4c78a8", s=60, label="distance to control")
        ax.scatter(disease_dist, y, color="#e45756", s=60, label="distance to disease")
        for i, group in enumerate(groups):
            ax.plot([control_dist[i], disease_dist[i]], [i, i], color="gray", alpha=0.45)
        ax.set_yticks(y)
        ax.set_yticklabels([short_group_name(group) for group in groups], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Centroid distance")
        ax.set_title(model)
        ax.legend(fontsize=8)
    fig.suptitle("Raw centroid distances for each behavior group", fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_requested_centroid_distances(rows, output: Path):
    groups = requested_group_order(rows)
    models = ["ALTER+BGA", "ALTER+BGA+METIS"]
    by_model = {
        model: {row["group"]: row for row in rows if row["model"] == model}
        for model in models
    }

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), constrained_layout=True, sharex=True)
    bar_width = 0.18
    x = np.arange(len(groups))

    for ax, model in zip(axes, models):
        control_dist = [by_model[model][group]["distance_to_control_centroid"] for group in groups]
        disease_dist = [by_model[model][group]["distance_to_disease_centroid"] for group in groups]
        ax.bar(
            x - bar_width / 2,
            control_dist,
            width=bar_width,
            color="#4c78a8",
            label="distance to control centroid",
        )
        ax.bar(
            x + bar_width / 2,
            disease_dist,
            width=bar_width,
            color="#e45756",
            label="distance to disease centroid",
        )
        for i, (c_dist, d_dist) in enumerate(zip(control_dist, disease_dist)):
            closer = "C" if c_dist < d_dist else "D"
            lower = min(c_dist, d_dist)
            ax.text(i, lower + 0.08, closer, ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(model)
        ax.set_ylabel("Centroid distance")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.2)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([short_group_name(group) for group in groups], fontsize=8)
    fig.suptitle(
        "Requested groups: raw distance to control and disease centroids",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_requested_mod_distance(rows, output: Path):
    groups = requested_group_order(rows)
    models = ["ALTER+BGA", "ALTER+BGA+METIS"]
    by_model = {
        model: {row["group"]: row for row in rows if row["model"] == model}
        for model in models
    }
    x = np.arange(len(groups))
    width = 0.36

    fig, ax = plt.subplots(figsize=(13, 6), constrained_layout=True)
    for offset, model, hatch in [
        (-width / 2, "ALTER+BGA", ""),
        (width / 2, "ALTER+BGA+METIS", "//"),
    ]:
        values = [abs(by_model[model][group]["signed_distance"]) for group in groups]
        colors = [GROUP_COLORS[group] for group in groups]
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=colors,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.6,
            label=model,
            alpha=0.9,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.04,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([short_group_name(group) for group in groups], fontsize=8)
    ax.set_ylabel("|distance to control - distance to disease|")
    ax.set_title("Requested groups: centroid separation strength, 8 behavior types")
    model_legend = [
        Patch(facecolor="white", edgecolor="black", label="ALTER+BGA"),
        Patch(facecolor="white", edgecolor="black", hatch="//", label="ALTER+BGA+METIS"),
    ]
    group_legend = [
        Patch(facecolor=GROUP_COLORS[group], edgecolor="black", label=short_group_name(group).replace("\n", " "))
        for group in groups
    ]
    first_legend = ax.legend(handles=model_legend, loc="upper left", fontsize=9, title="Model")
    ax.add_artist(first_legend)
    ax.legend(handles=group_legend, loc="upper right", fontsize=7, title="8 groups", ncol=2)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    csv_path = Path(args.csv)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = read_rows(csv_path)
    plot_signed_distance(rows, output)
    mod_output = output.with_name(output.stem + "_mod.png")
    plot_mod_distance(rows, mod_output)
    pair_output = output.with_name(output.stem + "_pairs.png")
    plot_distance_pairs(rows, pair_output)
    requested_output = output.with_name(output.stem + "_requested_groups.png")
    plot_requested_centroid_distances(rows, requested_output)
    requested_mod_output = output.with_name(output.stem + "_requested_groups_mod.png")
    plot_requested_mod_distance(rows, requested_mod_output)
    print(output)
    print(mod_output)
    print(pair_output)
    print(requested_output)
    print(requested_mod_output)


if __name__ == "__main__":
    main()
