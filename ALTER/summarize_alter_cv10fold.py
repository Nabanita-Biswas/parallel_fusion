#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


METRIC_KEYS = {
    "best_epoch": "Epoch",
    "val_auc": "Val AUC",
    "test_auc": "Test AUC",
    "accuracy": "Test Accuracy",
    "f1": "micro F1",
    "sensitivity": "Test Sensitivity",
    "specificity": "Test Specificity",
    "tn": "TN",
    "fp": "FP",
    "fn": "FN",
    "tp": "TP",
    "confusion_matrix": "Confusion Matrix",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize ALTER 10-fold result directories into per-fold and mean/std CSV output."
    )
    parser.add_argument(
        "--result_dirs",
        nargs="+",
        required=True,
        help="Result directory names or absolute paths, one per fold.",
    )
    parser.add_argument(
        "--result_root",
        default="/home/user/ankit/Brain_graph1/ALTER/result",
        help="Base directory for relative result dir names.",
    )
    parser.add_argument(
        "--label",
        required=True,
        help="Model label to embed in the output, e.g. ALTER or ALTER+BGA.",
    )
    parser.add_argument(
        "--output_csv",
        default=None,
        help="Optional explicit output CSV path. Defaults to ALTER/<label>_cv10fold_summary.csv.",
    )
    return parser.parse_args()


def resolve_result_dir(name: str, result_root: Path) -> Path:
    p = Path(name)
    if p.is_absolute():
        return p
    return result_root / name


def load_best_record(result_dir: Path) -> dict:
    arr = np.load(result_dir / "training_process.npy", allow_pickle=True)
    records = list(arr)
    best = max(records, key=lambda r: (r.get("Val AUC", float("-inf")), r.get("Epoch", -1)))
    return best


def build_row(result_dir: Path, best: dict, fold_idx: int) -> dict[str, object]:
    row: dict[str, object] = {
        "label": "",
        "fold": fold_idx,
        "result_dir": result_dir.name,
    }
    for out_key, rec_key in METRIC_KEYS.items():
        row[out_key] = best.get(rec_key)
    return row


def mean_std_rows(label: str, fold_rows: list[dict[str, object]]) -> tuple[dict[str, object], dict[str, object]]:
    numeric_keys = ["accuracy", "val_auc", "test_auc", "f1", "sensitivity", "specificity"]
    mean_row = {"label": label, "fold": "mean", "result_dir": ""}
    std_row = {"label": label, "fold": "std", "result_dir": ""}
    for key in ["best_epoch", "tn", "fp", "fn", "tp", "confusion_matrix"]:
        mean_row[key] = ""
        std_row[key] = ""
    for key in numeric_keys:
        values = np.asarray([float(r[key]) for r in fold_rows], dtype=float)
        mean_row[key] = float(values.mean())
        std_row[key] = float(values.std())
    return mean_row, std_row


def main() -> None:
    args = parse_args()
    result_root = Path(args.result_root)
    label_slug = args.label.lower().replace("+", "plus").replace(" ", "_")
    output_csv = Path(args.output_csv) if args.output_csv else Path(
        f"/home/user/ankit/Brain_graph1/ALTER/{label_slug}_cv10fold_summary.csv"
    )

    fold_rows: list[dict[str, object]] = []
    for fold_idx, name in enumerate(args.result_dirs):
        result_dir = resolve_result_dir(name, result_root)
        best = load_best_record(result_dir)
        row = build_row(result_dir, best, fold_idx)
        row["label"] = args.label
        fold_rows.append(row)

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
        "test_auc",
        "f1",
        "sensitivity",
        "specificity",
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fold_rows)
        writer.writerow(mean_row)
        writer.writerow(std_row)

    print(f"Saved summary to {output_csv}")
    print(f"Mean test_auc: {mean_row['test_auc']:.6f}")
    print(f"Std test_auc: {std_row['test_auc']:.6f}")


if __name__ == "__main__":
    main()
