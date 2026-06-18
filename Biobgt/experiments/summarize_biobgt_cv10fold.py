#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize BioBGT 10-fold results into per-fold and mean/std CSV output."
    )
    parser.add_argument("--result_dirs", nargs="+", required=True)
    parser.add_argument("--label", default="BioBGT")
    parser.add_argument(
        "--output_csv",
        default="/home/user/ankit/Brain_graph1/Biobgt/biobgt_craddock_label_cv10fold_summary.csv",
    )
    return parser.parse_args()


def load_result(result_dir: Path) -> dict:
    with (result_dir / "results.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_row(label: str, fold_idx: int, result_dir: Path, result: dict) -> dict[str, object]:
    test = result["test"]
    return {
        "label": label,
        "fold": fold_idx,
        "result_dir": str(result_dir),
        "best_epoch": result.get("best_epoch"),
        "tn": test.get("tn"),
        "fp": test.get("fp"),
        "fn": test.get("fn"),
        "tp": test.get("tp"),
        "confusion_matrix": json.dumps(test.get("confusion_matrix")),
        "accuracy": test.get("acc"),
        "val_auc": result.get("best_val_auc"),
        "auc_roc": test.get("auc"),
        "f1_score": test.get("f1"),
        "sensitivity": test.get("sensitivity"),
        "specificity": test.get("specificity"),
    }


def mean_std_rows(label: str, fold_rows: list[dict[str, object]]) -> tuple[dict[str, object], dict[str, object]]:
    numeric_keys = ["accuracy", "val_auc", "auc_roc", "f1_score", "sensitivity", "specificity"]
    mean_row = {"label": label, "fold": "mean", "result_dir": ""}
    std_row = {"label": label, "fold": "std", "result_dir": ""}
    for key in ["best_epoch", "tn", "fp", "fn", "tp", "confusion_matrix"]:
        mean_row[key] = ""
        std_row[key] = ""
    for key in numeric_keys:
        values = np.asarray([float(row[key]) for row in fold_rows], dtype=float)
        mean_row[key] = float(values.mean())
        std_row[key] = float(values.std())
    return mean_row, std_row


def main() -> None:
    args = parse_args()
    output_csv = Path(args.output_csv)
    fold_rows = []

    for fold_idx, result_dir in enumerate(Path(path) for path in args.result_dirs):
        result = load_result(result_dir)
        fold_rows.append(build_row(args.label, fold_idx, result_dir, result))

    mean_row, std_row = mean_std_rows(args.label, fold_rows)
    fieldnames = [
        "label",
        "fold",
        "result_dir",
        "best_epoch",
        "tn",
        "fp",
        "fn",
        "tp",
        "confusion_matrix",
        "accuracy",
        "val_auc",
        "auc_roc",
        "f1_score",
        "sensitivity",
        "specificity",
    ]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fold_rows)
        writer.writerow(mean_row)
        writer.writerow(std_row)

    print(f"Saved summary to {output_csv}")
    print(f"Mean AUC-ROC: {mean_row['auc_roc']:.6f}")
    print(f"Std AUC-ROC: {std_row['auc_roc']:.6f}")


if __name__ == "__main__":
    main()
