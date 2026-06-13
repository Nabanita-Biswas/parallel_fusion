from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path("/home/user/ankit/Brain_graph1/ALTER/all_ablation_architectures.png")


def box(ax, x, y, w, h, text, fc, ec="#263b63", fs=9, bold=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        linespacing=1.15,
    )


def arrow(ax, x1, y1, x2, y2, color="#263b63", lw=1.6):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=lw,
            color=color,
            shrinkA=4,
            shrinkB=4,
        )
    )


def panel(ax, x, y, w, h, title, note=""):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#fbfbfd",
        edgecolor="#7c8aa6",
        linewidth=1.4,
        linestyle="--",
    )
    ax.add_patch(patch)
    ax.text(x + 0.015, y + h - 0.035, title, ha="left", va="top", fontsize=12, fontweight="bold")
    if note:
        ax.text(x + 0.015, y + 0.022, note, ha="left", va="bottom", fontsize=7.4, color="#555555")


def mini_pipeline(ax, x, y, title, middle, middle_color, note="", extra_after=None):
    panel(ax, x, y, 0.29, 0.18, title, note)
    box(ax, x + 0.018, y + 0.075, 0.065, 0.05, "ROI\nfeatures", "#e8f2ff", fs=8)
    box(ax, x + 0.108, y + 0.07, 0.083, 0.06, middle, middle_color, fs=8)
    if extra_after:
        box(ax, x + 0.205, y + 0.07, 0.055, 0.06, extra_after, "#f4cccc", ec="#a61c1c", fs=7.4)
        arrow(ax, x + 0.191, y + 0.10, x + 0.205, y + 0.10)
        arrow(ax, x + 0.260, y + 0.10, x + 0.275, y + 0.10)
        box(ax, x + 0.275, y + 0.075, 0.045, 0.05, "MLP\ncls", "#fce5cd", ec="#bf7f00", fs=7.2)
    else:
        box(ax, x + 0.225, y + 0.075, 0.047, 0.05, "MLP\ncls", "#fce5cd", ec="#bf7f00", fs=7.2)
        arrow(ax, x + 0.191, y + 0.10, x + 0.225, y + 0.10)
    arrow(ax, x + 0.083, y + 0.10, x + 0.108, y + 0.10)


def parallel_panel(ax, x, y):
    panel(
        ax,
        x,
        y,
        0.61,
        0.24,
        "8. ALTER+BGA+METIS ParallelFusion",
        "Final successful direction: preserve ALTER and add BGA/METIS as auxiliary branch.",
    )
    box(ax, x + 0.025, y + 0.108, 0.075, 0.058, "ROI\nfeatures", "#e8f2ff", fs=8)
    box(ax, x + 0.155, y + 0.155, 0.12, 0.055, "ALTER\ntransformer", "#d9ead3", ec="#38761d", fs=8.5)
    box(ax, x + 0.155, y + 0.065, 0.12, 0.055, "BGA+METIS\nbranch", "#fff2cc", ec="#bf7f00", fs=8.5)
    box(ax, x + 0.355, y + 0.105, 0.09, 0.07, "Concat +\nfusion\n+ residual", "#eadcf8", ec="#674ea7", fs=8)
    box(ax, x + 0.505, y + 0.115, 0.06, 0.055, "MLP\ncls", "#fce5cd", ec="#bf7f00", fs=8)
    arrow(ax, x + 0.100, y + 0.137, x + 0.155, y + 0.182, color="#38761d")
    arrow(ax, x + 0.100, y + 0.137, x + 0.155, y + 0.092, color="#bf7f00")
    arrow(ax, x + 0.275, y + 0.182, x + 0.355, y + 0.145, color="#38761d")
    arrow(ax, x + 0.275, y + 0.092, x + 0.355, y + 0.135, color="#bf7f00")
    arrow(ax, x + 0.445, y + 0.140, x + 0.505, y + 0.142, color="#674ea7")


def main():
    fig, ax = plt.subplots(figsize=(18, 12))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "Architectures of All ALTER+BGA/METIS Ablations", ha="center", va="top", fontsize=26, fontweight="bold")
    ax.text(0.5, 0.928, "Each ablation changes how ROI features are transformed before graph-level ASD/control classification.", ha="center", va="top", fontsize=13, color="#444444")

    mini_pipeline(
        ax,
        0.035,
        0.705,
        "1. ALTER baseline",
        "Original ALTER\ntransformer",
        "#d9ead3",
        "Reference model. Global whole-brain ROI interaction.",
    )
    mini_pipeline(
        ax,
        0.355,
        0.705,
        "2. ALTER+BGA",
        "Sequential patch\nBGA attention",
        "#d9eaf7",
        "Local patch attention, but patching is not graph-aware.",
    )
    mini_pipeline(
        ax,
        0.675,
        0.705,
        "3. ALTER+BGA+METIS",
        "METIS clusters\n+ BGA",
        "#fff2cc",
        "Connectivity-based ROI grouping replaces sequential patches.",
    )

    mini_pipeline(
        ax,
        0.035,
        0.475,
        "4. Gate",
        "METIS+BGA",
        "#fff2cc",
        "Learns how much BGA/METIS can change ROI features.",
        extra_after="Residual\ngate",
    )
    mini_pipeline(
        ax,
        0.355,
        0.475,
        "5. QualityGate",
        "METIS+BGA",
        "#fff2cc",
        "Downweights weak/mixed METIS clusters before classification.",
        extra_after="Cluster\nquality",
    )
    mini_pipeline(
        ax,
        0.675,
        0.475,
        "6. Quality + Threshold",
        "QualityGate\nfeatures",
        "#eadcf8",
        "Uses validation threshold instead of fixed 0.5 decision cutoff.",
        extra_after="Val-tuned\nthreshold",
    )

    panel(
        ax,
        0.035,
        0.245,
        0.29,
        0.18,
        "7. Soft + Quality + Threshold",
        "Bridge ROIs can contribute to a secondary cluster with smaller weight.",
    )
    box(ax, 0.053, 0.318, 0.065, 0.05, "ROI\nfeatures", "#e8f2ff", fs=8)
    box(ax, 0.145, 0.307, 0.085, 0.072, "Soft METIS\nmembership\n+ BGA", "#fff2cc", ec="#bf7f00", fs=7.8)
    box(ax, 0.252, 0.318, 0.05, 0.05, "MLP\ncls", "#fce5cd", ec="#bf7f00", fs=7.2)
    arrow(ax, 0.118, 0.343, 0.145, 0.343)
    arrow(ax, 0.230, 0.343, 0.252, 0.343)

    parallel_panel(ax, 0.355, 0.185)

    ax.text(
        0.04,
        0.075,
        "Why most replacement ablations were weaker: BGA/METIS could distort ALTER's useful global representation when clusters were imperfect.",
        fontsize=12,
        color="#333333",
    )
    ax.text(
        0.04,
        0.045,
        "Why ParallelFusion helped: it keeps ALTER as a protected branch and lets BGA/METIS add cluster-aware information only when useful.",
        fontsize=12,
        color="#7a2f00",
        fontweight="bold",
    )

    fig.savefig(OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
