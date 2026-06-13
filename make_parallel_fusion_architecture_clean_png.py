from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path("/home/user/ankit/Brain_graph1/ALTER/alter_bga_metis_parallel_fusion_architecture_clean.png")


def add_box(ax, x, y, w, h, text, face, edge="#1f3558", size=13, bold=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=face,
        edgecolor=edge,
        linewidth=2.0,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )


def add_arrow(ax, x1, y1, x2, y2, color="#263b63", lw=2.5):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=20,
            linewidth=lw,
            color=color,
            shrinkA=8,
            shrinkB=8,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(18, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        "ALTER+BGA+METIS Parallel Fusion",
        ha="center",
        va="top",
        fontsize=30,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.885,
        "Keep original ALTER features and add BGA/METIS as an auxiliary cluster-aware branch",
        ha="center",
        va="top",
        fontsize=15,
        color="#444444",
    )

    # Input.
    add_box(
        ax,
        0.04,
        0.43,
        0.17,
        0.18,
        "Input brain graph\n200 Craddock ROIs\nconnectivity + RRWP",
        "#e8f2ff",
        size=13,
        bold=True,
    )

    # Branch panels.
    ax.text(0.39, 0.78, "Branch 1: Original ALTER", ha="center", fontsize=17, fontweight="bold")
    ax.text(0.39, 0.30, "Branch 2: BGA + METIS", ha="center", fontsize=17, fontweight="bold")

    add_box(
        ax,
        0.29,
        0.62,
        0.20,
        0.14,
        "ALTER transformer\nlearns global whole-brain\nROI interactions",
        "#d9ead3",
        edge="#38761d",
        size=13,
    )
    add_box(
        ax,
        0.29,
        0.16,
        0.20,
        0.14,
        "METIS clusters + BGA\nintra/inter-cluster attention\nlearns modular signal",
        "#fff2cc",
        edge="#bf7f00",
        size=13,
    )

    # Fusion.
    add_box(
        ax,
        0.60,
        0.40,
        0.18,
        0.20,
        "Parallel fusion\nconcat branches\nlinear layer\n+ ALTER residual",
        "#eadcf8",
        edge="#674ea7",
        size=13,
        bold=True,
    )

    # Classifier.
    add_box(
        ax,
        0.84,
        0.43,
        0.13,
        0.15,
        "Graph-level\nclassifier\nASD / Control",
        "#f4cccc",
        edge="#a61c1c",
        size=13,
        bold=True,
    )

    # Arrows.
    add_arrow(ax, 0.21, 0.52, 0.29, 0.69)
    add_arrow(ax, 0.21, 0.52, 0.29, 0.23)
    add_arrow(ax, 0.49, 0.69, 0.60, 0.54, color="#38761d")
    add_arrow(ax, 0.49, 0.23, 0.60, 0.46, color="#bf7f00")
    add_arrow(ax, 0.78, 0.50, 0.84, 0.50, color="#674ea7")

    # Short notes only.
    ax.text(
        0.06,
        0.08,
        "Why this helps: BGA/METIS no longer replaces ALTER. If cluster grouping helps, fusion uses it; if it hurts, the ALTER residual still preserves the original signal.",
        fontsize=13,
        ha="left",
        va="center",
        color="#333333",
    )
    ax.text(
        0.06,
        0.035,
        "Current finding: 3-seed mean slightly improves Accuracy/AUC/F1/Specificity over ALTER, but Sensitivity is lower.",
        fontsize=13,
        ha="left",
        va="center",
        color="#7a2f00",
    )

    fig.savefig(OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
