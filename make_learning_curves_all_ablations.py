from __future__ import annotations

from pathlib import Path

import pandas as pd

from failure_analysis_report import plot_learning_curves


BASE = Path("/home/user/ankit/Brain_graph1/ALTER")
OUT_DIR = BASE / "failure_analysis"
RESULT_ROOT = BASE / "result"


SUMMARY_FILES = [
    ("ALTER", BASE / "alter_cv10fold_summary.csv"),
    ("ALTER+BGA", BASE / "alter_bga_cv10fold_summary.csv"),
    ("BGA+METIS", BASE / "alter_bga_metis_cv10fold_summary.csv"),
    ("Gate", BASE / "alter_bga_metis_gate_cv10fold_summary.csv"),
    ("QualityGate", BASE / "alter_bga_metis_quality_gate_cv10fold_summary.csv"),
    ("Quality+Threshold", BASE / "alter_bga_metis_quality_gate_threshold_ba_cv10fold_summary.csv"),
    ("Soft+Quality+Threshold", BASE / "alter_bga_metis_soft_quality_threshold_ba_cv10fold_summary.csv"),
    ("ParallelFusion seed42", BASE / "alter_bga_metis_parallel_fusion_cv10fold_summary.csv"),
    ("ParallelFusion seed52", BASE / "alter_bga_metis_parallel_fusion_seed52_cv10fold_summary.csv"),
    ("ParallelFusion seed62", BASE / "alter_bga_metis_parallel_fusion_seed62_cv10fold_summary.csv"),
]


def dirs_from_summary(path: Path) -> list[str]:
    df = pd.read_csv(path)
    folds = df[~df["fold"].astype(str).isin(["mean", "std"])].copy()
    folds["fold"] = folds["fold"].astype(int)
    folds = folds.sort_values("fold")
    return folds["result_dir"].astype(str).tolist()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    groups = []
    missing = []
    for label, path in SUMMARY_FILES:
        if not path.exists():
            missing.append(str(path))
            continue
        groups.append([label, *dirs_from_summary(path)])

    if missing:
        print("Skipped missing summary files:")
        for path in missing:
            print(path)

    plot_learning_curves(groups, RESULT_ROOT, OUT_DIR)
    all_path = OUT_DIR / "learning_curves_all_ablations.png"
    (OUT_DIR / "learning_curves.png").replace(all_path)
    all_path.replace(OUT_DIR / "learning_curves.png")
    print(OUT_DIR / "learning_curves.png")


if __name__ == "__main__":
    main()
