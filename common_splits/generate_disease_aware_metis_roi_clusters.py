#!/usr/bin/env python3
from __future__ import annotations

import argparse
from math import ceil
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate fold-local disease-aware METIS ROI clusters. "
            "Only train_idx subjects from the split file are used, so validation/test data are not leaked."
        )
    )
    parser.add_argument("--bundle_path", type=Path, required=True)
    parser.add_argument("--split_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--cluster_count", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=12)
    parser.add_argument(
        "--disease_lambda",
        type=float,
        default=0.25,
        help="Strength of ASD-control edge-difference weighting.",
    )
    parser.add_argument(
        "--positive_only",
        action="store_true",
        help="Use positive mean connectivity as the base graph instead of absolute mean connectivity.",
    )
    parser.add_argument(
        "--disease_label",
        type=float,
        default=1.0,
        help="Label value treated as disease/ASD. The other label is treated as control.",
    )
    return parser.parse_args()


def load_bundle(bundle_path: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = np.load(bundle_path, allow_pickle=True).item()
    if "corr" not in payload:
        raise KeyError(f"'corr' key not found in bundle: {bundle_path}")
    if "label" not in payload:
        raise KeyError(f"'label' key not found in bundle: {bundle_path}")

    corr = np.asarray(payload["corr"], dtype=np.float32)
    labels = np.asarray(payload["label"])
    if corr.ndim != 3:
        raise ValueError(f"Expected corr shape [subjects, nodes, nodes], got {corr.shape}")
    if labels.shape[0] != corr.shape[0]:
        raise ValueError(f"label length {labels.shape[0]} does not match corr subjects {corr.shape[0]}")
    return corr, labels


def load_train_idx(split_path: Path) -> np.ndarray:
    split = np.load(split_path, allow_pickle=True)
    if "train_idx" not in split:
        raise KeyError(f"'train_idx' not found in split file: {split_path}")
    return np.asarray(split["train_idx"], dtype=np.int64)


def minmax_scale(mat: np.ndarray) -> np.ndarray:
    max_value = float(mat.max())
    if max_value <= 0:
        return np.zeros_like(mat, dtype=np.float32)
    return (mat / max_value).astype(np.float32)


def build_disease_aware_graph(
    corr: np.ndarray,
    labels: np.ndarray,
    top_k: int,
    disease_lambda: float,
    positive_only: bool,
    disease_label: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    disease_mask = labels == disease_label
    control_mask = ~disease_mask
    if disease_mask.sum() == 0 or control_mask.sum() == 0:
        raise ValueError(
            f"Need both disease and control subjects in train split; "
            f"got disease={int(disease_mask.sum())}, control={int(control_mask.sum())}"
        )

    if positive_only:
        base = np.clip(corr.mean(axis=0), a_min=0.0, a_max=None)
    else:
        base = np.abs(corr).mean(axis=0)

    disease_mean = corr[disease_mask].mean(axis=0)
    control_mean = corr[control_mask].mean(axis=0)
    disease_diff = np.abs(disease_mean - control_mean)

    base_scaled = minmax_scale(base)
    diff_scaled = minmax_scale(disease_diff)
    graph = base_scaled + disease_lambda * diff_scaled
    np.fill_diagonal(graph, 0.0)

    keep = np.zeros_like(graph, dtype=bool)
    for i in range(graph.shape[0]):
        neighbor_idx = np.argsort(graph[i])[-top_k:]
        keep[i, neighbor_idx] = True
    keep = keep | keep.T
    graph = np.where(keep, graph, 0.0).astype(np.float32)
    np.fill_diagonal(graph, 0.0)
    return graph, base_scaled, diff_scaled


def run_metis(graph: np.ndarray, cluster_count: int) -> np.ndarray:
    try:
        import pymetis  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pymetis is required. Install it in the active environment before running this script."
        ) from exc

    adjacency = []
    for i in range(graph.shape[0]):
        adjacency.append(np.where(graph[i] > 0)[0].tolist())
    _, membership = pymetis.part_graph(cluster_count, adjacency=adjacency)
    return np.asarray(membership, dtype=np.int64)


def cluster_ids_to_layout(cluster_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique_ids = np.unique(cluster_ids)
    clusters = [np.where(cluster_ids == cluster_id)[0] for cluster_id in unique_ids]
    max_cluster_size = max(len(cluster) for cluster in clusters)
    cluster_index = np.zeros((len(clusters), max_cluster_size), dtype=np.int64)
    cluster_mask = np.zeros((len(clusters), max_cluster_size), dtype=bool)
    for idx, cluster in enumerate(clusters):
        cluster_index[idx, : len(cluster)] = cluster
        cluster_mask[idx, : len(cluster)] = True
    return cluster_index, cluster_mask


def main() -> None:
    args = parse_args()
    corr, labels = load_bundle(args.bundle_path)
    train_idx = load_train_idx(args.split_path)
    corr_train = corr[train_idx]
    labels_train = labels[train_idx]

    num_nodes = corr_train.shape[1]
    cluster_count = args.cluster_count or ceil(num_nodes / args.patch_size)
    graph, base_graph, disease_diff_graph = build_disease_aware_graph(
        corr=corr_train,
        labels=labels_train,
        top_k=args.top_k,
        disease_lambda=args.disease_lambda,
        positive_only=args.positive_only,
        disease_label=args.disease_label,
    )
    cluster_ids = run_metis(graph, cluster_count)
    cluster_index, cluster_mask = cluster_ids_to_layout(cluster_ids)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_path,
        cluster_ids=cluster_ids,
        cluster_index=cluster_index,
        cluster_mask=cluster_mask,
        group_graph=graph,
        base_graph=base_graph,
        disease_diff_graph=disease_diff_graph,
        cluster_count=cluster_count,
        top_k=args.top_k,
        patch_size=args.patch_size,
        disease_lambda=args.disease_lambda,
        disease_label=args.disease_label,
        positive_only=args.positive_only,
        train_subject_count=len(train_idx),
        disease_subject_count=int((labels_train == args.disease_label).sum()),
        control_subject_count=int((labels_train != args.disease_label).sum()),
    )
    print(args.output_path)


if __name__ == "__main__":
    main()
