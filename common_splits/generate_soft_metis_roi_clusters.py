#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a hard METIS ROI cluster file into an overlapping soft-membership cluster file. "
            "Bridge ROIs can participate in secondary clusters when their connectivity to those clusters is strong."
        )
    )
    parser.add_argument("--hard_cluster_file", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument(
        "--overlap_count",
        type=int,
        default=1,
        help="Maximum number of secondary clusters each ROI can join.",
    )
    parser.add_argument(
        "--min_ratio",
        type=float,
        default=0.75,
        help="Secondary-cluster score must be at least this fraction of the primary-cluster score.",
    )
    parser.add_argument(
        "--secondary_weight",
        type=float,
        default=0.5,
        help="Maximum raw weight assigned to secondary memberships before per-ROI normalization.",
    )
    return parser.parse_args()


def load_hard_cluster_file(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    data = np.load(path, allow_pickle=True)
    if "cluster_index" not in data or "cluster_mask" not in data:
        raise KeyError(f"{path} must contain cluster_index and cluster_mask")
    if "group_graph" not in data:
        raise KeyError(f"{path} must contain group_graph for soft membership scoring")
    cluster_index = np.asarray(data["cluster_index"], dtype=np.int64)
    cluster_mask = np.asarray(data["cluster_mask"], dtype=bool)
    group_graph = np.asarray(data["group_graph"], dtype=np.float32)
    metadata = {key: data[key] for key in data.files if key not in {"cluster_index", "cluster_mask"}}
    return cluster_index, cluster_mask, group_graph, metadata


def cluster_members(cluster_index: np.ndarray, cluster_mask: np.ndarray) -> list[np.ndarray]:
    return [cluster_index[i, cluster_mask[i]] for i in range(cluster_index.shape[0])]


def mean_connectivity_to_cluster(graph: np.ndarray, node: int, members: np.ndarray) -> float:
    members = members[members != node]
    if members.size == 0:
        return 0.0
    return float(np.abs(graph[node, members]).mean())


def build_soft_memberships(
    clusters: list[np.ndarray],
    graph: np.ndarray,
    overlap_count: int,
    min_ratio: float,
    secondary_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if overlap_count < 0:
        raise ValueError("overlap_count must be >= 0")
    if min_ratio < 0.0:
        raise ValueError("min_ratio must be >= 0")
    if not 0.0 < secondary_weight <= 1.0:
        raise ValueError("secondary_weight must be in (0, 1]")

    num_nodes = graph.shape[0]
    primary_cluster = np.full(num_nodes, -1, dtype=np.int64)
    node_memberships: dict[int, list[tuple[int, float]]] = defaultdict(list)

    for cluster_id, members in enumerate(clusters):
        for node in members:
            primary_cluster[int(node)] = cluster_id
            node_memberships[int(node)].append((cluster_id, 1.0))

    for node in range(num_nodes):
        primary = int(primary_cluster[node])
        if primary < 0:
            raise ValueError(f"Node {node} was not found in any primary METIS cluster")

        cluster_scores = []
        for cluster_id, members in enumerate(clusters):
            score = mean_connectivity_to_cluster(graph, node, members)
            cluster_scores.append((cluster_id, score))

        primary_score = max(cluster_scores[primary][1], 1e-6)
        secondary_candidates = [
            (cluster_id, score)
            for cluster_id, score in cluster_scores
            if cluster_id != primary and score > 0.0 and score >= min_ratio * primary_score
        ]
        secondary_candidates.sort(key=lambda item: item[1], reverse=True)

        for cluster_id, score in secondary_candidates[:overlap_count]:
            weight = min(secondary_weight, secondary_weight * score / primary_score)
            node_memberships[node].append((cluster_id, float(weight)))

    # Normalize membership weights per ROI so duplicated bridge ROIs do not dominate the representation.
    cluster_to_nodes: dict[int, list[int]] = defaultdict(list)
    cluster_to_weights: dict[int, list[float]] = defaultdict(list)
    membership_count = np.zeros(num_nodes, dtype=np.int64)
    for node, memberships in node_memberships.items():
        total_weight = sum(weight for _, weight in memberships)
        for cluster_id, weight in memberships:
            cluster_to_nodes[cluster_id].append(node)
            cluster_to_weights[cluster_id].append(weight / total_weight)
            membership_count[node] += 1

    cluster_count = len(clusters)
    max_cluster_size = max(len(cluster_to_nodes[i]) for i in range(cluster_count))
    soft_index = np.zeros((cluster_count, max_cluster_size), dtype=np.int64)
    soft_mask = np.zeros((cluster_count, max_cluster_size), dtype=bool)
    soft_weight = np.zeros((cluster_count, max_cluster_size), dtype=np.float32)
    for cluster_id in range(cluster_count):
        nodes = np.asarray(cluster_to_nodes[cluster_id], dtype=np.int64)
        weights = np.asarray(cluster_to_weights[cluster_id], dtype=np.float32)
        order = np.argsort(nodes)
        nodes = nodes[order]
        weights = weights[order]
        soft_index[cluster_id, : nodes.size] = nodes
        soft_mask[cluster_id, : nodes.size] = True
        soft_weight[cluster_id, : nodes.size] = weights

    return soft_index, soft_mask, soft_weight, membership_count


def main() -> None:
    args = parse_args()
    cluster_index, cluster_mask, group_graph, metadata = load_hard_cluster_file(args.hard_cluster_file)
    clusters = cluster_members(cluster_index, cluster_mask)
    soft_index, soft_mask, soft_weight, membership_count = build_soft_memberships(
        clusters=clusters,
        graph=group_graph,
        overlap_count=args.overlap_count,
        min_ratio=args.min_ratio,
        secondary_weight=args.secondary_weight,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_path,
        **metadata,
        cluster_index=soft_index,
        cluster_mask=soft_mask,
        cluster_weight=soft_weight,
        hard_cluster_index=cluster_index,
        hard_cluster_mask=cluster_mask,
        soft_membership_count=membership_count,
        soft_overlap_count=args.overlap_count,
        soft_min_ratio=args.min_ratio,
        soft_secondary_weight=args.secondary_weight,
    )
    print(args.output_path)
    print(f"mean memberships per ROI: {membership_count.mean():.3f}")
    print(f"bridge ROI count: {int((membership_count > 1).sum())}")


if __name__ == "__main__":
    main()
