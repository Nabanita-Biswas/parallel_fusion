from pathlib import Path
import argparse
import csv
import numpy as np
import statistics


METRIC_KEYS = [
    ("accuracy", lambda r: (r["TN"] + r["TP"]) / (r["TN"] + r["FP"] + r["FN"] + r["TP"])),
    ("val_auc", lambda r: r["Val AUC"]),
    ("test_auc", lambda r: r["Test AUC"]),
    ("f1", lambda r: r["micro F1"]),
    ("sensitivity", lambda r: r["Test Sensitivity"]),
    ("specificity", lambda r: r["Test Specificity"]),
]


def best_record(metrics_path: Path):
    arr = np.load(metrics_path, allow_pickle=True)
    records = list(arr)
    return max(records, key=lambda r: (r.get("Val AUC", float("-inf")), r.get("Epoch", -1)))


def main():
    parser = argparse.ArgumentParser(description="Summarize multi-seed ALTER+BGA results")
    parser.add_argument("--result_root", type=Path, default=Path("/home/user/ankit/Brain_graph1/ALTER/result"))
    parser.add_argument("--result_dirs", nargs="+", required=True, help="Directory names under result_root")
    parser.add_argument("--output_csv", type=Path, default=Path("/home/user/ankit/Brain_graph1/ALTER/alter_bga_multiseed_summary.csv"))
    args = parser.parse_args()

    rows = []
    metric_values = {name: [] for name, _ in METRIC_KEYS}

    for result_dir_name in args.result_dirs:
        metrics_path = args.result_root / result_dir_name / "training_process.npy"
        best = best_record(metrics_path)
        row = {
            "result_dir": result_dir_name,
            "best_epoch": int(best["Epoch"]),
            "tn": int(best["TN"]),
            "fp": int(best["FP"]),
            "fn": int(best["FN"]),
            "tp": int(best["TP"]),
            "confusion_matrix": str(best["Confusion Matrix"]),
        }
        for metric_name, getter in METRIC_KEYS:
            value = float(getter(best))
            row[metric_name] = value
            metric_values[metric_name].append(value)
        rows.append(row)

    summary = {
        "result_dir": "mean",
        "best_epoch": "",
        "tn": "",
        "fp": "",
        "fn": "",
        "tp": "",
        "confusion_matrix": "",
    }
    summary_std = {
        "result_dir": "std",
        "best_epoch": "",
        "tn": "",
        "fp": "",
        "fn": "",
        "tp": "",
        "confusion_matrix": "",
    }
    for metric_name, values in metric_values.items():
        summary[metric_name] = statistics.mean(values)
        summary_std[metric_name] = statistics.pstdev(values) if len(values) > 1 else 0.0

    fieldnames = list(rows[0].keys())
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(summary)
        writer.writerow(summary_std)

    print(f"saved summary: {args.output_csv}")
    print("means:")
    for metric_name, _ in METRIC_KEYS:
        print(f"  {metric_name}: {summary[metric_name]:.6f}")
    print("std:")
    for metric_name, _ in METRIC_KEYS:
        print(f"  {metric_name}: {summary_std[metric_name]:.6f}")


if __name__ == "__main__":
    main()
