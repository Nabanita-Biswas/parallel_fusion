#!/usr/bin/env python3
import argparse
import csv
import re
import subprocess
from pathlib import Path


TAG_RE = re.compile(r"patch(?P<patch>\d+)_gate(?P<gate>[0-9.]+)_dropout(?P<dropout>[0-9.]+)\.log$")
RESULT_RE = re.compile(r"result_dir=(?P<result_dir>\S+)")


def read_result_dirs(log_file: Path):
    dirs = []
    for line in log_file.read_text(errors="replace").splitlines():
        match = RESULT_RE.search(line)
        if match:
            dirs.append(Path(match.group("result_dir")).name)
    seen = set()
    ordered = []
    for result_dir in dirs:
        if result_dir not in seen:
            seen.add(result_dir)
            ordered.append(result_dir)
    return ordered


def metric(row, key, percent=False):
    value = float(row[key])
    if percent and value > 1:
        value /= 100.0
    return f"{value:.4f}"


def run_summary(alter_dir: Path, label: str, result_dirs, output_csv: Path):
    cmd = [
        "python3",
        str(alter_dir / "summarize_alter_cv10fold.py"),
        "--label",
        label,
        "--result_dirs",
        *result_dirs,
        "--output_csv",
        str(output_csv),
    ]
    subprocess.run(cmd, cwd=alter_dir, check=True)


def load_mean_std(summary_csv: Path):
    with summary_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    mean = next(row for row in rows if row["fold"] == "mean")
    std = next(row for row in rows if row["fold"] == "std")
    return mean, std


def update_report(report_csv: Path, rows_to_add):
    with report_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys())
    labels = {row["variant"] for row in rows_to_add}
    rows = [row for row in rows if row["variant"] not in labels]
    rows.extend(rows_to_add)
    rows.sort(key=lambda row: (0 if row["setting"] == "single_split" else 1, row["variant"]))

    with report_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alter_dir", default="/home/user/ankit/Brain_graph1/ALTER")
    parser.add_argument("--log_dir", required=True)
    parser.add_argument("--report_csv", default="/home/user/ankit/Brain_graph1/ALTER/alter_all_variants_single_split_and_cv10fold_report.csv")
    parser.add_argument("--summary_dir", default="/home/user/ankit/Brain_graph1/ALTER")
    parser.add_argument("--min_folds", type=int, default=10)
    args = parser.parse_args()

    alter_dir = Path(args.alter_dir)
    log_dir = Path(args.log_dir)
    summary_dir = Path(args.summary_dir)
    report_csv = Path(args.report_csv)
    rows_to_add = []

    for log_file in sorted(log_dir.glob("patch*_gate*_dropout*.log")):
        match = TAG_RE.search(log_file.name)
        if not match:
            continue
        patch = match.group("patch")
        gate = match.group("gate")
        dropout = match.group("dropout")
        result_dirs = read_result_dirs(log_file)
        if len(result_dirs) < args.min_folds:
            print(f"Skipping incomplete {log_file.name}: {len(result_dirs)} folds")
            continue

        label = f"ALTER+BGA+METIS+Gate_p{patch}_g{gate}_d{dropout}"
        safe_gate = gate.replace(".", "")
        safe_dropout = dropout.replace(".", "")
        summary_csv = summary_dir / f"alter_bga_metis_gate_p{patch}_g{safe_gate}_d{safe_dropout}_cv10fold_summary.csv"
        run_summary(alter_dir, label, result_dirs[: args.min_folds], summary_csv)
        mean, std = load_mean_std(summary_csv)
        rows_to_add.append(
            {
                "setting": "10_fold_cv",
                "variant": label,
                "accuracy": metric(mean, "accuracy", percent=True),
                "test_auc": metric(mean, "test_auc"),
                "f1": metric(mean, "f1"),
                "sensitivity": metric(mean, "sensitivity", percent=True),
                "specificity": metric(mean, "specificity", percent=True),
                "std_accuracy": metric(std, "accuracy", percent=True),
                "std_test_auc": metric(std, "test_auc"),
                "std_f1": metric(std, "f1"),
                "std_sensitivity": metric(std, "sensitivity", percent=True),
                "std_specificity": metric(std, "specificity", percent=True),
                "source": str(summary_csv),
            }
        )

    if rows_to_add:
        update_report(report_csv, rows_to_add)
    print(f"Merged {len(rows_to_add)} complete sweep summaries into {report_csv}")


if __name__ == "__main__":
    main()
