#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate shared 10-fold label-stratified 8:1:1 train/val/test splits."
    )
    parser.add_argument(
        "--labels_path",
        type=Path,
        required=True,
        help="Path to Y.npy for the atlas-specific ABIDE dataset.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory where fold_XX.npz and metadata files will be written.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master seed used for the outer 10-fold split and inner per-fold val split.",
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=10,
        help="Number of outer folds. Defaults to 10.",
    )
    return parser.parse_args()


def counts(indices: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    unique, freq = np.unique(labels[indices], return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(unique, freq)}


def main() -> None:
    args = parse_args()
    labels = np.load(args.labels_path)
    if labels.ndim != 1:
        labels = labels.reshape(-1)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(
        n_splits=args.n_splits, shuffle=True, random_state=args.seed
    )

    summary_rows: list[dict[str, object]] = []
    manifest = {
        "labels_path": str(args.labels_path),
        "seed": args.seed,
        "n_splits": args.n_splits,
        "split_strategy": "outer StratifiedKFold on binary labels; inner StratifiedShuffleSplit on remaining labels",
        "target_ratio": {"train": 0.8, "val": 0.1, "test": 0.1},
        "fold_files": [],
    }

    all_test = []
    n = len(labels)

    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(np.zeros(n), labels)):
        # Remaining 90% -> split into train 80% / val 10% of full dataset.
        # Within the 90% remainder, val must be 1/9 and train 8/9.
        inner_seed = args.seed + fold_idx
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=1 / 9, random_state=inner_seed
        )
        train_sub_idx, val_sub_idx = next(
            sss.split(np.zeros(len(trainval_idx)), labels[trainval_idx])
        )
        train_idx = trainval_idx[train_sub_idx]
        val_idx = trainval_idx[val_sub_idx]

        # Sanity checks.
        assert len(set(train_idx) & set(val_idx)) == 0
        assert len(set(train_idx) & set(test_idx)) == 0
        assert len(set(val_idx) & set(test_idx)) == 0
        assert len(train_idx) + len(val_idx) + len(test_idx) == n

        fold_path = output_dir / f"fold_{fold_idx:02d}.npz"
        np.savez(
            fold_path,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            seed=args.seed,
            inner_seed=inner_seed,
            fold=fold_idx,
        )

        train_counts = counts(train_idx, labels)
        val_counts = counts(val_idx, labels)
        test_counts = counts(test_idx, labels)

        summary_rows.append(
            {
                "fold": fold_idx,
                "file": fold_path.name,
                "train_size": int(len(train_idx)),
                "val_size": int(len(val_idx)),
                "test_size": int(len(test_idx)),
                "train_label_counts": json.dumps(train_counts, sort_keys=True),
                "val_label_counts": json.dumps(val_counts, sort_keys=True),
                "test_label_counts": json.dumps(test_counts, sort_keys=True),
            }
        )
        manifest["fold_files"].append(str(fold_path))
        all_test.append(np.asarray(test_idx))

    stacked_test = np.concatenate(all_test)
    assert len(np.unique(stacked_test)) == n, "Each sample should appear in exactly one test fold."

    with (output_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    with (output_dir / "fold_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Wrote {args.n_splits} folds to {output_dir}")
    print(f"Manifest: {output_dir / 'manifest.json'}")
    print(f"Summary: {output_dir / 'fold_summary.csv'}")


if __name__ == "__main__":
    main()
