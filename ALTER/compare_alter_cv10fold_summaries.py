#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two ALTER-style 10-fold summary CSVs and write a compact report CSV."
    )
    parser.add_argument("--reference_csv", required=True, help="Summary CSV for the reference method.")
    parser.add_argument("--comparison_csv", required=True, help="Summary CSV for the comparison method.")
    parser.add_argument(
        "--output_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/alter_cv10fold_comparison.csv",
        help="Where to save the compact comparison CSV.",
    )
    return parser.parse_args()


def load_mean_std(summary_csv: Path) -> tuple[str, dict[str, float], dict[str, float]]:
    with summary_csv.open() as f:
        rows = list(csv.DictReader(f))
    label = rows[0]["label"]
    mean_row = next(r for r in rows if r["fold"] == "mean")
    std_row = next(r for r in rows if r["fold"] == "std")
    keys = ["accuracy", "val_auc", "test_auc", "f1", "sensitivity", "specificity"]
    mean = {k: float(mean_row[k]) for k in keys}
    std = {k: float(std_row[k]) for k in keys}
    return label, mean, std


def main() -> None:
    args = parse_args()
    ref_label, ref_mean, ref_std = load_mean_std(Path(args.reference_csv))
    cmp_label, cmp_mean, cmp_std = load_mean_std(Path(args.comparison_csv))

    rows = []
    for label, mean, std in [(ref_label, ref_mean, ref_std), (cmp_label, cmp_mean, cmp_std)]:
        rows.append(
            {
                "variant": label,
                "accuracy_mean": mean["accuracy"],
                "accuracy_std": std["accuracy"],
                "val_auc_mean": mean["val_auc"],
                "val_auc_std": std["val_auc"],
                "test_auc_mean": mean["test_auc"],
                "test_auc_std": std["test_auc"],
                "f1_mean": mean["f1"],
                "f1_std": std["f1"],
                "sensitivity_mean": mean["sensitivity"],
                "sensitivity_std": std["sensitivity"],
                "specificity_mean": mean["specificity"],
                "specificity_std": std["specificity"],
                "delta_accuracy_vs_reference": 0.0 if label == ref_label else mean["accuracy"] - ref_mean["accuracy"],
                "delta_test_auc_vs_reference": 0.0 if label == ref_label else mean["test_auc"] - ref_mean["test_auc"],
                "delta_f1_vs_reference": 0.0 if label == ref_label else mean["f1"] - ref_mean["f1"],
                "delta_sensitivity_vs_reference": 0.0 if label == ref_label else mean["sensitivity"] - ref_mean["sensitivity"],
                "delta_specificity_vs_reference": 0.0 if label == ref_label else mean["specificity"] - ref_mean["specificity"],
            }
        )

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved comparison to {output_csv}")


if __name__ == "__main__":
    main()
