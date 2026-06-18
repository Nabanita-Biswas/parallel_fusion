#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def parse_args():
    ap = argparse.ArgumentParser(description="Analyze saved METIS ROI clusters.")
    ap.add_argument("--cluster_file", required=True, help="Path to saved .npz cluster file")
    ap.add_argument("--output_csv", default=None, help="Optional CSV output for per-cluster statistics")
    ap.add_argument("--top_bridge", type=int, default=5, help="How many likely bridge ROIs to show per cluster")
    return ap.parse_args()


def load_cluster_file(path: Path):
    arr = np.load(path, allow_pickle=True)
    required = {"cluster_index", "cluster_mask", "group_graph"}
    missing = required.difference(arr.files)
    if missing:
        raise ValueError(f"Missing keys in cluster file: {sorted(missing)}")
    cluster_index = arr["cluster_index"]
    cluster_mask = arr["cluster_mask"].astype(bool)
    group_graph = arr["group_graph"].astype(np.float64)
    clusters = [cluster_index[i][cluster_mask[i]].astype(int) for i in range(cluster_index.shape[0])]
    return arr, clusters, group_graph


def safe_mean(x):
    return float(np.mean(x)) if len(x) else 0.0


def safe_std(x):
    return float(np.std(x)) if len(x) else 0.0


def cluster_stats(clusters, G, top_bridge=5):
    within_abs_all = []
    between_abs_all = []
    cluster_between_means = []

    for i, ci in enumerate(clusters):
        sub = G[np.ix_(ci, ci)]
        eye_mask = ~np.eye(len(ci), dtype=bool)
        within_abs_all.append(float(np.abs(sub[eye_mask]).mean()) if len(ci) > 1 else 0.0)
        for j, cj in enumerate(clusters):
            if j <= i:
                continue
            between_abs_all.append(float(np.abs(G[np.ix_(ci, cj)]).mean()))

    overall_within_abs = safe_mean(within_abs_all)
    overall_between_abs = safe_mean(between_abs_all)

    rows = []
    for cid, idx in enumerate(clusters):
        idx_set = set(map(int, idx.tolist()))
        others = np.array([i for i in range(G.shape[0]) if i not in idx_set], dtype=int)
        sub = G[np.ix_(idx, idx)]
        eye_mask = ~np.eye(len(idx), dtype=bool)
        internal_vals = sub[eye_mask] if len(idx) > 1 else np.array([], dtype=np.float64)
        internal_mean = safe_mean(internal_vals)
        internal_abs_mean = safe_mean(np.abs(internal_vals))

        if len(others):
            ext_vals = G[np.ix_(idx, others)]
            external_mean = float(ext_vals.mean())
            external_abs_mean = float(np.abs(ext_vals).mean())
        else:
            external_mean = 0.0
            external_abs_mean = 0.0

        separation_ratio = internal_abs_mean / (external_abs_mean + 1e-8)

        in_strength = sub.sum(axis=1) - np.diag(sub)
        out_strength = G[np.ix_(idx, others)].sum(axis=1) if len(others) else np.zeros(len(idx))
        out_abs_strength = np.abs(G[np.ix_(idx, others)]).sum(axis=1) if len(others) else np.zeros(len(idx))
        bridge_ratio = out_abs_strength / (np.abs(in_strength) + 1e-8)
        bridge_pairs = sorted(
            [(int(roi), float(ins), float(outs), float(br)) for roi, ins, outs, br in zip(idx, in_strength, out_strength, bridge_ratio)],
            key=lambda t: t[3],
            reverse=True,
        )
        likely_bridge = [bp[0] for bp in bridge_pairs[:top_bridge]]
        weak_count = int(np.sum(bridge_ratio > 1.0))

        ext_clusters = []
        for j, cj in enumerate(clusters):
            if j == cid:
                continue
            vals = G[np.ix_(idx, cj)]
            ext_clusters.append((j, float(vals.mean()), float(np.abs(vals).mean())))
        ext_clusters.sort(key=lambda t: t[2], reverse=True)
        top_external = [f"{j}:{abs_mean:.3f}" for j, _, abs_mean in ext_clusters[:3]]

        if separation_ratio >= 4.0 and weak_count <= max(1, len(idx) // 6):
            quality_category = "strong"
            interpretation = "cohesive core-like cluster"
        elif separation_ratio >= 2.5:
            quality_category = "moderate"
            interpretation = "reasonably cohesive but with bridge ROIs"
        else:
            quality_category = "weak"
            interpretation = "mixed or weakly separated cluster"

        disease_note = (
            "May preserve subsystem-level disease signal well."
            if separation_ratio >= 4.0
            else "Could dilute subtle disease signal if abnormal ROIs are a minority."
            if separation_ratio >= 2.5
            else "High risk of averaging away disease-relevant abnormalities."
        )

        rows.append(
            {
                "cluster_id": cid,
                "size": int(len(idx)),
                "roi_ids": " ".join(map(str, idx.tolist())),
                "internal_mean": internal_mean,
                "internal_abs_mean": internal_abs_mean,
                "external_mean": external_mean,
                "external_abs_mean": external_abs_mean,
                "separation_ratio": separation_ratio,
                "quality_category": quality_category,
                "weak_or_bridge_roi_count": weak_count,
                "likely_bridge_rois": " ".join(map(str, likely_bridge)),
                "top_external_clusters": " ".join(top_external),
                "interpretation": interpretation,
                "disease_note": disease_note,
            }
        )

    category_counts = {"strong": 0, "moderate": 0, "weak": 0}
    for row in rows:
        category_counts[row["quality_category"]] += 1

    return rows, {
        "overall_within_abs_mean": overall_within_abs,
        "overall_between_abs_mean": overall_between_abs,
        "cluster_size_mean": safe_mean([len(c) for c in clusters]),
        "cluster_size_std": safe_std([len(c) for c in clusters]),
        "category_counts": category_counts,
    }


def print_report(path: Path, rows, summary):
    print(f"Cluster file: {path}")
    print(f"Overall within-cluster abs mean: {summary['overall_within_abs_mean']:.4f}")
    print(f"Overall between-cluster abs mean: {summary['overall_between_abs_mean']:.4f}")
    print(f"Cluster size mean/std: {summary['cluster_size_mean']:.2f} / {summary['cluster_size_std']:.2f}")
    print(
        "Category counts: "
        f"strong={summary['category_counts']['strong']} "
        f"moderate={summary['category_counts']['moderate']} "
        f"weak={summary['category_counts']['weak']}"
    )
    print()
    for row in rows:
        print(
            f"Cluster {row['cluster_id']:02d} | size={row['size']} | "
            f"internal_abs={row['internal_abs_mean']:.4f} | external_abs={row['external_abs_mean']:.4f} | "
            f"sep={row['separation_ratio']:.2f} | category={row['quality_category']} | "
            f"bridge_count={row['weak_or_bridge_roi_count']}"
        )
        print(f"  ROIs: {row['roi_ids']}")
        print(f"  Likely bridge ROIs: {row['likely_bridge_rois']}")
        print(f"  Top external clusters: {row['top_external_clusters']}")
        print(f"  Biology: {row['interpretation']}")
        print(f"  Disease note: {row['disease_note']}")
        print()


def save_csv(rows, output_csv: Path):
    fieldnames = list(rows[0].keys())
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_ranked_csv(rows, output_csv: Path, summary):
    ranked_rows = sorted(rows, key=lambda r: (-r["separation_ratio"], r["cluster_id"]))
    fieldnames = list(ranked_rows[0].keys()) + [
        "summary_strong_count",
        "summary_moderate_count",
        "summary_weak_count",
    ]
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in ranked_rows:
            row = dict(row)
            row["summary_strong_count"] = ""
            row["summary_moderate_count"] = ""
            row["summary_weak_count"] = ""
            writer.writerow(row)
        writer.writerow(
            {
                "cluster_id": "SUMMARY",
                "quality_category": "counts",
                "summary_strong_count": summary["category_counts"]["strong"],
                "summary_moderate_count": summary["category_counts"]["moderate"],
                "summary_weak_count": summary["category_counts"]["weak"],
            }
        )


def main():
    args = parse_args()
    cluster_file = Path(args.cluster_file)
    arr, clusters, G = load_cluster_file(cluster_file)
    rows, summary = cluster_stats(clusters, G, top_bridge=args.top_bridge)
    print_report(cluster_file, rows, summary)
    if args.output_csv:
        save_csv(rows, Path(args.output_csv))
        print(f"Saved per-cluster CSV to {args.output_csv}")
        ranked_csv = Path(args.output_csv).with_name(Path(args.output_csv).stem + "_ranked.csv")
        save_ranked_csv(rows, ranked_csv, summary)
        print(f"Saved ranked CSV to {ranked_csv}")


if __name__ == "__main__":
    main()
