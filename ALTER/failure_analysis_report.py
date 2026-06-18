#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create failure-analysis plots for ALTER/BGA/METIS ablations and learning curves."
    )
    parser.add_argument(
        "--report_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/alter_all_variants_single_split_and_cv10fold_report.csv",
    )
    parser.add_argument(
        "--result_root",
        default="/home/user/ankit/Brain_graph1/ALTER/result",
    )
    parser.add_argument(
        "--variant_dirs",
        nargs="+",
        action="append",
        metavar=("LABEL", "DIR"),
        help=(
            "Learning-curve group. Pass as: --variant_dirs LABEL DIR1 DIR2 ... DIR10. "
            "Can be repeated for multiple variants."
        ),
    )
    parser.add_argument(
        "--output_dir",
        default="/home/user/ankit/Brain_graph1/ALTER/failure_analysis",
    )
    return parser.parse_args()


def load_report(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: Dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in {"", None} else float("nan")


def plot_ablation_bars(rows: List[Dict[str, str]], output_dir: Path) -> None:
    selected_variants = [
        "ALTER",
        "ALTER+BGA",
        "ALTER+BGA+METIS",
        "ALTER+BGA+METIS+Gate",
        "ALTER+BGA+METIS+QualityGate",
        "ALTER+BGA+METIS+QualityGate+ThresholdBA",
        "ALTER+BGA+METIS+SoftQualityThresholdBA",
        "ALTER+BGA+METIS+ParallelFusion",
        "ALTER+BGA+METIS+ParallelFusion_seed52",
        "ALTER+BGA+METIS+ParallelFusion_seed62",
        "ALTER+BGA+METIS+ParallelFusion_3seed_mean",
    ]
    short_names = {
        "ALTER": "ALTER",
        "ALTER+BGA": "BGA",
        "ALTER+BGA+METIS": "BGA+METIS",
        "ALTER+BGA+METIS+Gate": "Gate",
        "ALTER+BGA+METIS+QualityGate": "QualityGate",
        "ALTER+BGA+METIS+QualityGate+ThresholdBA": "Quality+Thr",
        "ALTER+BGA+METIS+SoftQualityThresholdBA": "Soft+Quality+Thr",
        "ALTER+BGA+METIS+ParallelFusion": "Parallel seed42",
        "ALTER+BGA+METIS+ParallelFusion_seed52": "Parallel seed52",
        "ALTER+BGA+METIS+ParallelFusion_seed62": "Parallel seed62",
        "ALTER+BGA+METIS+ParallelFusion_3seed_mean": "Parallel 3-seed mean",
    }
    cv_lookup = {
        row["variant"]: row
        for row in rows
        if row["setting"] == "10_fold_cv" and row["variant"] in selected_variants
    }
    cv_rows = [cv_lookup[name] for name in selected_variants if name in cv_lookup]

    labels = [short_names.get(row["variant"], row["variant"]) for row in cv_rows]
    auc = np.array([as_float(row, "test_auc") for row in cv_rows])
    acc = np.array([as_float(row, "accuracy") for row in cv_rows])
    f1 = np.array([as_float(row, "f1") for row in cv_rows])

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(14, len(labels) * 0.78), 7.5), constrained_layout=True)
    ax.bar(x - width, auc, width, label="Test AUC", color="#3E6D9C")
    ax.bar(x, acc, width, label="Accuracy", color="#E08A2E")
    ax.bar(x + width, f1, width, label="F1", color="#4E9A51")
    ax.axhline(0.6759, color="#23395B", linestyle="--", linewidth=1.2, label="ALTER AUC")
    ax.axhline(0.6380, color="#8B1E3F", linestyle=":", linewidth=1.2, label="ALTER Acc/F1")
    ax.set_title("Ablation comparison with ParallelFusion 3-seed result", fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.45, max(0.72, np.nanmax(auc) + 0.03))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax.legend(ncol=5, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output_dir / "ablation_scores.png", dpi=180)
    plt.close(fig)


def load_training_process(result_dir: Path) -> List[Dict[str, float]]:
    arr = np.load(result_dir / "training_process.npy", allow_pickle=True)
    return list(arr)


def stack_metric(curves: List[List[Dict[str, float]]], metric: str) -> np.ndarray:
    min_len = min(len(curve) for curve in curves)
    return np.asarray([[float(row[metric]) for row in curve[:min_len]] for curve in curves], dtype=float)


def plot_learning_curves(variant_dirs: Iterable[List[str]], result_root: Path, output_dir: Path) -> None:
    if not variant_dirs:
        return

    metrics = [
        ("Val AUC", "Validation AUC"),
        ("Test AUC", "Test AUC"),
        ("Test Accuracy", "Test Accuracy"),
        ("Test Loss", "Test Loss"),
    ]
    with plt.rc_context({"font.size": 9}):
        fig, axes = plt.subplots(len(metrics), 1, figsize=(11, 13), constrained_layout=True)
        if len(metrics) == 1:
            axes = [axes]

        for group in variant_dirs:
            label, *dirs = group
            curves = []
            for item in dirs:
                result_dir = Path(item)
                if not result_dir.is_absolute():
                    result_dir = result_root / result_dir
                curves.append(load_training_process(result_dir))

            for ax, (metric, title) in zip(axes, metrics):
                values = stack_metric(curves, metric)
                mean = values.mean(axis=0)
                std = values.std(axis=0)
                epochs = np.arange(len(mean))
                ax.plot(epochs, mean, label=label)
                ax.fill_between(epochs, mean - std, mean + std, alpha=0.16)
                ax.set_title(title)
                ax.set_xlabel("Epoch")
                ax.grid(alpha=0.25)

        axes[0].legend(fontsize=8, ncol=2)
        fig.suptitle("Learning curves across folds", fontweight="bold")
        fig.savefig(output_dir / "learning_curves.png", dpi=180)
        plt.close(fig)


def write_markdown_summary(rows: List[Dict[str, str]], output_dir: Path) -> None:
    cv_rows = [row for row in rows if row["setting"] == "10_fold_cv"]
    alter = next((row for row in cv_rows if row["variant"] == "ALTER"), None)
    best_auc = max(cv_rows, key=lambda row: as_float(row, "test_auc"))
    best_acc = max(cv_rows, key=lambda row: as_float(row, "accuracy"))
    best_f1 = max(cv_rows, key=lambda row: as_float(row, "f1"))

    lines = [
        "# Failure Analysis Summary",
        "",
        "## Main observation",
        "",
        "BGA/METIS variants can get close to ALTER in AUC, but most fail to improve accuracy/F1.",
        "This means probability ranking is sometimes competitive, but the final decision boundary and class separation remain weak.",
        "",
        "## Key rows",
        "",
    ]
    if alter:
        lines.append(
            f"- ALTER baseline: AUC={alter['test_auc']}, Acc={alter['accuracy']}, F1={alter['f1']}, "
            f"Sen={alter['sensitivity']}, Spec={alter['specificity']}."
        )
    lines.extend(
        [
            f"- Best AUC variant: {best_auc['variant']} with AUC={best_auc['test_auc']}, "
            f"Acc={best_auc['accuracy']}, F1={best_auc['f1']}.",
            f"- Best accuracy variant: {best_acc['variant']} with Acc={best_acc['accuracy']}, "
            f"AUC={best_acc['test_auc']}, F1={best_acc['f1']}.",
            f"- Best F1 variant: {best_f1['variant']} with F1={best_f1['f1']}, "
            f"AUC={best_f1['test_auc']}, Acc={best_f1['accuracy']}.",
            "",
            "## Interpretation",
            "",
            "- Sequential or hard clustering can mix biologically different ROIs and dilute ASD-specific signals.",
            "- METIS improves biological grouping, but average-connectivity clusters are not always disease-discriminative.",
            "- Quality gates and soft membership reduce damage, but may also suppress true ASD signal if the cluster score is not disease-specific.",
            "- Threshold tuning changes accuracy/sensitivity/specificity, but does not improve AUC because AUC depends on ranking, not class cutoff.",
            "",
            "## Recommended next ablations",
            "",
            "- Parallel ALTER + BGA/METIS fusion, so BGA adds information without replacing ALTER features.",
            "- Disease-aware soft clusters with smaller secondary weights.",
            "- ROI/attention analysis of samples where ALTER is correct but BGA/METIS is wrong.",
        ]
    )
    (output_dir / "failure_analysis_summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_report(Path(args.report_csv))
    plot_ablation_bars(rows, output_dir)
    plot_learning_curves(args.variant_dirs or [], Path(args.result_root), output_dir)
    write_markdown_summary(rows, output_dir)
    print(output_dir)
    print(output_dir / "ablation_scores.png")
    print(output_dir / "learning_curves.png")
    print(output_dir / "failure_analysis_summary.md")


if __name__ == "__main__":
    main()
