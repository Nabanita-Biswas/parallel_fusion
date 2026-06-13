#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

from compare_bga_metis_sample_predictions import (
    DEFAULT_BGA_DIRS,
    DEFAULT_METIS_DIRS,
    choose_device,
    load_bundle,
    load_model,
    resolve_dirs,
)
from alter.models.LRBGT.lrbgt import add_full_rrwp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze graph-level features before final classifier for ALTER+BGA vs ALTER+BGA+METIS."
    )
    parser.add_argument(
        "--bundle_path",
        default="/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock.npy",
    )
    parser.add_argument(
        "--fold_dir",
        default="/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_label_stratified_10fold_seed42",
    )
    parser.add_argument(
        "--sample_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/sample_prediction_comparison.csv",
    )
    parser.add_argument("--result_root", default="/home/user/ankit/Brain_graph1/ALTER/result")
    parser.add_argument("--bga_result_dirs", nargs=10, default=DEFAULT_BGA_DIRS)
    parser.add_argument("--metis_result_dirs", nargs=10, default=DEFAULT_METIS_DIRS)
    parser.add_argument(
        "--metis_cluster_dir",
        default="/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_label_stratified_10fold_seed42/metis_patch16_top12",
    )
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--bga_dropout", type=float, default=0.1)
    parser.add_argument("--bga_use_patch_attn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--output_dir",
        default="/home/user/ankit/Brain_graph1/ALTER/bga_metis_sample_comparison/graph_features",
    )
    return parser.parse_args()


def load_sample_groups(path: Path) -> Dict[int, Dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {int(row["sample_id"]): row for row in rows}


@torch.no_grad()
def extract_graph_feature(model, time_series, corr, sample_ids, batch_size, device) -> np.ndarray:
    features: List[np.ndarray] = []
    for start in range(0, len(sample_ids), batch_size):
        ids = sample_ids[start : start + batch_size]
        ts = torch.from_numpy(time_series[ids]).float().to(device)
        node_feature = torch.from_numpy(corr[ids]).float().to(device)
        bz = node_feature.shape[0]

        if model.pos_encoding == "identity":
            pos_emb = model.node_identity.expand(bz, *model.node_identity.shape)
            node_feature = torch.cat([node_feature, pos_emb], dim=-1)

        if model.pos_encoding == "rrwp":
            pos_emb = add_full_rrwp(node_feature, model.pos_embed_dim)
            node_feature = torch.cat([node_feature, pos_emb], dim=-1)

        for atten in model.attention_list:
            node_feature, _ = atten(node_feature)

        node_feature = model.dim_reduction(node_feature)
        graph_feature = node_feature.reshape((bz, -1))
        features.append(graph_feature.detach().cpu().numpy())
    return np.concatenate(features, axis=0)


def write_feature_index(path: Path, records: Sequence[Dict[str, object]]) -> None:
    fieldnames = [
        "sample_id",
        "fold",
        "label",
        "label_name",
        "group",
        "bga_feature_row",
        "metis_feature_row",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def centroid_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def write_centroid_distances(
    path: Path,
    bga_features: np.ndarray,
    metis_features: np.ndarray,
    records: Sequence[Dict[str, object]],
) -> None:
    groups = sorted({str(record["group"]) for record in records})
    labels = sorted({str(record["label_name"]) for record in records})

    def centroid(features: np.ndarray, key: str, value: str) -> np.ndarray:
        idx = [i for i, record in enumerate(records) if str(record[key]) == value]
        return features[idx].mean(axis=0)

    bga_label_centroids = {label: centroid(bga_features, "label_name", label) for label in labels}
    metis_label_centroids = {label: centroid(metis_features, "label_name", label) for label in labels}

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "group",
                "count",
                "distance_to_control_centroid",
                "distance_to_disease_centroid",
                "closer_to",
            ]
        )
        for model_name, features, label_centroids in [
            ("ALTER+BGA", bga_features, bga_label_centroids),
            ("ALTER+BGA+METIS", metis_features, metis_label_centroids),
        ]:
            for group in groups:
                idx = [i for i, record in enumerate(records) if str(record["group"]) == group]
                group_centroid = features[idx].mean(axis=0)
                d_control = centroid_distance(group_centroid, label_centroids["control"])
                d_disease = centroid_distance(group_centroid, label_centroids["disease"])
                writer.writerow(
                    [
                        model_name,
                        group,
                        len(idx),
                        f"{d_control:.6f}",
                        f"{d_disease:.6f}",
                        "control" if d_control < d_disease else "disease",
                    ]
                )


def write_shift_stats(
    path: Path,
    bga_features: np.ndarray,
    metis_features: np.ndarray,
    records: Sequence[Dict[str, object]],
) -> None:
    groups = sorted({str(record["group"]) for record in records})
    shift = metis_features - bga_features
    shift_norm = np.linalg.norm(shift, axis=1)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "count", "mean_shift_norm", "std_shift_norm"])
        for group in groups:
            idx = [i for i, record in enumerate(records) if str(record["group"]) == group]
            values = shift_norm[idx]
            writer.writerow([group, len(idx), f"{values.mean():.6f}", f"{values.std():.6f}"])


def plot_pca(
    path: Path,
    bga_features: np.ndarray,
    metis_features: np.ndarray,
    records: Sequence[Dict[str, object]],
) -> None:
    combined = np.vstack([bga_features, metis_features])
    pca = PCA(n_components=2, random_state=42)
    projected = pca.fit_transform(combined)
    bga_p = projected[: len(bga_features)]
    metis_p = projected[len(bga_features) :]

    label_colors = {"control": "#3f6f8f", "disease": "#b7634d"}
    groups = [str(record["group"]) for record in records]
    labels = [str(record["label_name"]) for record in records]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, title, proj in [
        (axes[0], "ALTER+BGA graph features", bga_p),
        (axes[1], "ALTER+BGA+METIS graph features", metis_p),
    ]:
        for label_name, color in label_colors.items():
            idx = [i for i, label in enumerate(labels) if label == label_name]
            ax.scatter(
                proj[idx, 0],
                proj[idx, 1],
                s=16,
                alpha=0.65,
                c=color,
                label=label_name,
                edgecolors="none",
            )
        fail_idx = [i for i, group in enumerate(groups) if "correct" in group and "wrong" in group]
        ax.scatter(
            proj[fail_idx, 0],
            proj[fail_idx, 1],
            s=38,
            facecolors="none",
            edgecolors="black",
            linewidths=0.7,
            label="model disagreement",
        )
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Graph-level feature PCA before final classifier, variance={pca.explained_variance_ratio_.sum():.3f}",
        fontweight="bold",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_shift_pca(path: Path, bga_features, metis_features, records) -> None:
    shift = metis_features - bga_features
    pca = PCA(n_components=2, random_state=42)
    projected = pca.fit_transform(shift)
    groups = sorted({str(record["group"]) for record in records})
    cmap = plt.get_cmap("tab20")

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    for i, group in enumerate(groups):
        idx = [j for j, record in enumerate(records) if str(record["group"]) == group]
        ax.scatter(projected[idx, 0], projected[idx, 1], s=18, alpha=0.7, color=cmap(i), label=group)
    ax.set_title("PCA of graph-feature shift: METIS feature - BGA feature")
    ax.set_xlabel("Shift PC1")
    ax.set_ylabel("Shift PC2")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_bga_correct_metis_wrong_shift_pca(path: Path, bga_features, metis_features, records) -> None:
    wanted = [
        ("control_bga_correct_metis_wrong", "Control: ALTER+BGA correct, ALTER+BGA+METIS wrong", "#3f6f8f"),
        ("disease_bga_correct_metis_wrong", "Disease: ALTER+BGA correct, ALTER+BGA+METIS wrong", "#b7634d"),
    ]
    shift = metis_features - bga_features
    selected_idx = [
        i
        for i, record in enumerate(records)
        if str(record["group"]) in {group for group, _, _ in wanted}
    ]
    if len(selected_idx) < 2:
        raise ValueError("Need at least two selected samples for PCA plot.")

    pca = PCA(n_components=2, random_state=42)
    projected_selected = pca.fit_transform(shift[selected_idx])
    projected = np.zeros((len(records), 2), dtype=float)
    for local_i, global_i in enumerate(selected_idx):
        projected[global_i] = projected_selected[local_i]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, (group, title, color) in zip(axes, wanted):
        idx = [i for i, record in enumerate(records) if str(record["group"]) == group]
        ax.scatter(
            projected[idx, 0],
            projected[idx, 1],
            s=42,
            alpha=0.78,
            color=color,
            edgecolors="black",
            linewidths=0.35,
            label="control" if group.startswith("control") else "disease",
        )
        ax.axhline(0.0, color="gray", linewidth=0.7, linestyle="--", alpha=0.7)
        ax.axvline(0.0, color="gray", linewidth=0.7, linestyle="--", alpha=0.7)
        ax.set_title(f"{title}\nn={len(idx)}")
        ax.set_xlabel("Shift PC1")
        ax.set_ylabel("Shift PC2")
        ax.legend(loc="best", fontsize=9)

    fig.suptitle(
        "Graph-feature shift only for samples where BGA is correct and METIS is wrong",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_bga_correct_metis_wrong_feature_positions(
    path: Path, bga_features, metis_features, records
) -> None:
    wanted = [
        (
            "control_bga_correct_metis_wrong",
            "Control: BGA correct, METIS wrong",
            "#1f77b4",
            "#17becf",
            "control ALTER+BGA",
            "control ALTER+BGA+METIS",
        ),
        (
            "disease_bga_correct_metis_wrong",
            "Disease: BGA correct, METIS wrong",
            "#d62728",
            "#ff7f0e",
            "disease ALTER+BGA",
            "disease ALTER+BGA+METIS",
        ),
    ]
    selected_idx = [
        i
        for i, record in enumerate(records)
        if str(record["group"]) in {group for group, *_ in wanted}
    ]
    if len(selected_idx) < 2:
        raise ValueError("Need at least two selected samples for PCA plot.")

    combined_selected = np.vstack([bga_features[selected_idx], metis_features[selected_idx]])
    pca = PCA(n_components=2, random_state=42)
    projected_selected = pca.fit_transform(combined_selected)
    bga_projected = np.zeros((len(records), 2), dtype=float)
    metis_projected = np.zeros((len(records), 2), dtype=float)
    for local_i, global_i in enumerate(selected_idx):
        bga_projected[global_i] = projected_selected[local_i]
        metis_projected[global_i] = projected_selected[len(selected_idx) + local_i]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), constrained_layout=True)
    for ax, (group, title, bga_color, metis_color, bga_label, metis_label) in zip(axes, wanted):
        idx = [i for i, record in enumerate(records) if str(record["group"]) == group]
        for i in idx:
            ax.plot(
                [bga_projected[i, 0], metis_projected[i, 0]],
                [bga_projected[i, 1], metis_projected[i, 1]],
                color="gray",
                alpha=0.25,
                linewidth=0.8,
            )
        ax.scatter(
            bga_projected[idx, 0],
            bga_projected[idx, 1],
            s=42,
            alpha=0.82,
            color=bga_color,
            edgecolors="black",
            linewidths=0.3,
            label=bga_label,
        )
        ax.scatter(
            metis_projected[idx, 0],
            metis_projected[idx, 1],
            s=42,
            alpha=0.82,
            color=metis_color,
            marker="^",
            edgecolors="black",
            linewidths=0.3,
            label=metis_label,
        )
        ax.axhline(0.0, color="gray", linewidth=0.7, linestyle="--", alpha=0.7)
        ax.axvline(0.0, color="gray", linewidth=0.7, linestyle="--", alpha=0.7)
        ax.set_title(f"{title}\nn={len(idx)}")
        ax.set_xlabel("Graph-feature PC1")
        ax.set_ylabel("Graph-feature PC2")
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(
        "Graph-feature positions before final classifier: ALTER+BGA vs ALTER+BGA+METIS",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_both_correct_shift_pca(path: Path, bga_features, metis_features, records) -> None:
    wanted = [
        ("control_both_correct", "Control: ALTER+BGA correct, ALTER+BGA+METIS correct", "#3f6f8f"),
        ("disease_both_correct", "Disease: ALTER+BGA correct, ALTER+BGA+METIS correct", "#b7634d"),
    ]
    shift = metis_features - bga_features
    selected_idx = [
        i
        for i, record in enumerate(records)
        if str(record["group"]) in {group for group, _, _ in wanted}
    ]
    if len(selected_idx) < 2:
        raise ValueError("Need at least two selected samples for PCA plot.")

    pca = PCA(n_components=2, random_state=42)
    projected_selected = pca.fit_transform(shift[selected_idx])
    projected = np.zeros((len(records), 2), dtype=float)
    for local_i, global_i in enumerate(selected_idx):
        projected[global_i] = projected_selected[local_i]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, (group, title, color) in zip(axes, wanted):
        idx = [i for i, record in enumerate(records) if str(record["group"]) == group]
        ax.scatter(
            projected[idx, 0],
            projected[idx, 1],
            s=36,
            alpha=0.72,
            color=color,
            edgecolors="black",
            linewidths=0.25,
            label="control" if group.startswith("control") else "disease",
        )
        ax.axhline(0.0, color="gray", linewidth=0.7, linestyle="--", alpha=0.7)
        ax.axvline(0.0, color="gray", linewidth=0.7, linestyle="--", alpha=0.7)
        ax.set_title(f"{title}\nn={len(idx)}")
        ax.set_xlabel("Shift PC1")
        ax.set_ylabel("Shift PC2")
        ax.legend(loc="best", fontsize=9)

    fig.suptitle(
        "Graph-feature shift only for samples where both BGA and METIS are correct",
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    time_series, corr, labels, _ = load_bundle(Path(args.bundle_path))
    sample_groups = load_sample_groups(Path(args.sample_csv))
    node_count = corr.shape[1]
    time_count = time_series.shape[2]
    device = choose_device(args.device)
    bga_dirs = resolve_dirs(Path(args.result_root), args.bga_result_dirs)
    metis_dirs = resolve_dirs(Path(args.result_root), args.metis_result_dirs)

    bga_features_by_id: Dict[int, np.ndarray] = {}
    metis_features_by_id: Dict[int, np.ndarray] = {}
    fold_by_id: Dict[int, int] = {}

    for fold in range(10):
        split = np.load(Path(args.fold_dir) / f"fold_{fold:02d}.npz", allow_pickle=True)
        test_idx = split["test_idx"].astype(int)
        cluster_file = Path(args.metis_cluster_dir) / f"fold_{fold:02d}_clusters.npz"

        bga_model = load_model(
            bga_dirs[fold] / "best_model.pt",
            node_count,
            time_count,
            device,
            args.patch_size,
            args.bga_use_patch_attn,
            args.bga_dropout,
            cluster_file=None,
        )
        bga_features = extract_graph_feature(
            bga_model, time_series, corr, test_idx, args.batch_size, device
        )
        del bga_model

        metis_model = load_model(
            metis_dirs[fold] / "best_model.pt",
            node_count,
            time_count,
            device,
            args.patch_size,
            args.bga_use_patch_attn,
            args.bga_dropout,
            cluster_file=str(cluster_file),
        )
        metis_features = extract_graph_feature(
            metis_model, time_series, corr, test_idx, args.batch_size, device
        )
        del metis_model

        for row_idx, sample_id in enumerate(test_idx):
            bga_features_by_id[int(sample_id)] = bga_features[row_idx]
            metis_features_by_id[int(sample_id)] = metis_features[row_idx]
            fold_by_id[int(sample_id)] = fold
        print(f"Extracted graph features for fold {fold:02d}")

    sample_ids = sorted(bga_features_by_id)
    bga_feature_matrix = np.stack([bga_features_by_id[sid] for sid in sample_ids])
    metis_feature_matrix = np.stack([metis_features_by_id[sid] for sid in sample_ids])
    records = []
    for row_idx, sample_id in enumerate(sample_ids):
        meta = sample_groups[sample_id]
        records.append(
            {
                "sample_id": sample_id,
                "fold": fold_by_id[sample_id],
                "label": int(labels[sample_id]),
                "label_name": meta["label_name"],
                "group": meta["group"],
                "bga_feature_row": row_idx,
                "metis_feature_row": row_idx,
            }
        )

    np.savez_compressed(
        output_dir / "graph_features_bga_vs_metis.npz",
        sample_ids=np.array(sample_ids, dtype=int),
        bga_features=bga_feature_matrix,
        metis_features=metis_feature_matrix,
    )
    write_feature_index(output_dir / "graph_feature_index.csv", records)
    write_centroid_distances(
        output_dir / "graph_feature_centroid_distances.csv",
        bga_feature_matrix,
        metis_feature_matrix,
        records,
    )
    write_shift_stats(
        output_dir / "graph_feature_shift_stats.csv",
        bga_feature_matrix,
        metis_feature_matrix,
        records,
    )
    plot_pca(output_dir / "graph_feature_pca.png", bga_feature_matrix, metis_feature_matrix, records)
    plot_shift_pca(
        output_dir / "graph_feature_shift_pca.png",
        bga_feature_matrix,
        metis_feature_matrix,
        records,
    )
    plot_bga_correct_metis_wrong_shift_pca(
        output_dir / "bga_correct_metis_wrong_shift_pca_2subplots.png",
        bga_feature_matrix,
        metis_feature_matrix,
        records,
    )
    plot_bga_correct_metis_wrong_feature_positions(
        output_dir / "bga_correct_metis_wrong_feature_positions_4colors.png",
        bga_feature_matrix,
        metis_feature_matrix,
        records,
    )
    plot_both_correct_shift_pca(
        output_dir / "both_correct_shift_pca_2subplots.png",
        bga_feature_matrix,
        metis_feature_matrix,
        records,
    )

    print(f"Saved graph-feature analysis to: {output_dir}")
    print(f"  {output_dir / 'graph_features_bga_vs_metis.npz'}")
    print(f"  {output_dir / 'graph_feature_index.csv'}")
    print(f"  {output_dir / 'graph_feature_centroid_distances.csv'}")
    print(f"  {output_dir / 'graph_feature_shift_stats.csv'}")
    print(f"  {output_dir / 'graph_feature_pca.png'}")
    print(f"  {output_dir / 'graph_feature_shift_pca.png'}")
    print(f"  {output_dir / 'bga_correct_metis_wrong_shift_pca_2subplots.png'}")
    print(f"  {output_dir / 'bga_correct_metis_wrong_feature_positions_4colors.png'}")
    print(f"  {output_dir / 'both_correct_shift_pca_2subplots.png'}")


if __name__ == "__main__":
    main()
