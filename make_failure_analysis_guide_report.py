from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image


BASE = Path("/home/user/ankit/Brain_graph1/ALTER")


def wrap(text: str, width: int = 92) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def add_text_page(pdf: PdfPages, title: str, sections: list[tuple[str, str]]) -> None:
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    fig.text(0.05, 0.94, title, fontsize=22, fontweight="bold", va="top")

    y = 0.86
    for heading, body in sections:
        fig.text(0.06, y, heading, fontsize=14, fontweight="bold", va="top")
        y -= 0.035
        fig.text(0.075, y, wrap(body), fontsize=11, va="top", linespacing=1.3)
        y -= 0.06 + 0.018 * (wrap(body).count("\n") + 1)
        if y < 0.08:
            break

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_image_page(pdf: PdfPages, image_path: Path, title: str, caption: str = "") -> None:
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0.04, 0.12, 0.92, 0.76])
    fig.text(0.05, 0.95, title, fontsize=20, fontweight="bold", va="top")
    ax.axis("off")

    if image_path.exists():
        img = Image.open(image_path)
        ax.imshow(img)
    else:
        ax.text(0.5, 0.5, f"Missing figure:\n{image_path}", ha="center", va="center", fontsize=14)

    if caption:
        fig.text(0.06, 0.055, wrap(caption, 110), fontsize=10, va="bottom")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_table_page(
    pdf: PdfPages,
    title: str,
    df: pd.DataFrame,
    caption: str = "",
    font_size: int = 8,
    scale_y: float = 1.45,
) -> None:
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.78])
    ax.axis("off")
    fig.text(0.05, 0.95, title, fontsize=20, fontweight="bold", va="top")

    shown = df.copy()
    for col in shown.columns:
        if pd.api.types.is_float_dtype(shown[col]):
            shown[col] = shown[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")

    table = ax.table(
        cellText=shown.values,
        colLabels=shown.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, scale_y)
    for (row, _col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(fontweight="bold", color="white")
            cell.set_facecolor("#24406f")
        else:
            cell.set_facecolor("#f4f6fa" if row % 2 == 0 else "white")

    if caption:
        fig.text(0.05, 0.035, wrap(caption, 115), fontsize=10, va="bottom")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def compact_variant_table(report_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(report_csv)
    keep_variants = [
        "ALTER",
        "ALTER+BGA",
        "ALTER+BGA+METIS",
        "ALTER+BGA+METIS+Gate",
        "ALTER+BGA+METIS+QualityGate",
        "ALTER+BGA+METIS+QualityGate+ThresholdBA",
        "ALTER+BGA+METIS+SoftQualityThresholdBA",
        "ALTER+BGA+METIS+SoftQualityThresholdBA_r0.85_w0.15",
        "ALTER+BGA+METIS+SoftQualityThresholdBA_r0.95_w0.15",
    ]
    out = df[(df["setting"] == "10_fold_cv") & (df["variant"].isin(keep_variants))].copy()
    out["Acc"] = out.apply(lambda r: f"{r['accuracy']:.4f} +/- {r['std_accuracy']:.4f}", axis=1)
    out["AUC"] = out.apply(lambda r: f"{r['test_auc']:.4f} +/- {r['std_test_auc']:.4f}", axis=1)
    out["F1"] = out.apply(lambda r: f"{r['f1']:.4f} +/- {r['std_f1']:.4f}", axis=1)
    out["Sen"] = out.apply(lambda r: f"{r['sensitivity']:.4f} +/- {r['std_sensitivity']:.4f}", axis=1)
    out["Spec"] = out.apply(lambda r: f"{r['specificity']:.4f} +/- {r['std_specificity']:.4f}", axis=1)
    return out[["variant", "Acc", "AUC", "F1", "Sen", "Spec"]]


def best_metric_table(report_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(report_csv)
    cv = df[df["setting"] == "10_fold_cv"].copy()
    rows = []
    for metric in ["test_auc", "accuracy", "f1", "sensitivity", "specificity"]:
        best = cv.sort_values(metric, ascending=False).iloc[0]
        rows.append(
            {
                "metric": metric,
                "best_variant": best["variant"],
                "value": best[metric],
                "std": best.get(f"std_{metric}", float("nan")),
            }
        )
    return pd.DataFrame(rows)


def top_roi_table(top_roi_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(top_roi_csv)
    return df.head(15).copy()


def make_report(args: argparse.Namespace) -> Path:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    report_csv = Path(args.report_csv)
    top_roi_csv = Path(args.top_roi_csv)

    with PdfPages(output) as pdf:
        add_text_page(
            pdf,
            "Failure Analysis Report: ALTER vs ALTER+BGA/METIS",
            [
                (
                    "Purpose",
                    "This report answers the guide's requested failure-analysis questions: tested variants, ablation effects, learning curves, high-attention ROIs, biological relevance for ASD, and where BGA/METIS fails compared with ALTER.",
                ),
                (
                    "Main conclusion",
                    "BGA/METIS variants can approach or slightly exceed ALTER in AUC, which means the ranking signal is sometimes useful. However, most variants do not beat ALTER in accuracy/F1 because the graph-level features shift strongly but do not consistently become more class-separable at the final classifier.",
                ),
                (
                    "Best current observation",
                    "ALTER remains the best overall CV model for accuracy/F1. The global Gate variant is the strongest BGA/METIS variant by AUC, while soft/quality/threshold variants improve specific behavior but still do not give a stable improvement over ALTER.",
                ),
            ],
        )

        add_table_page(
            pdf,
            "10-fold CV Variants Tested",
            compact_variant_table(report_csv),
            "Table answers: What variants were tested? It also shows which ablations helped AUC, accuracy, F1, sensitivity, and specificity.",
            font_size=7,
            scale_y=1.35,
        )

        add_table_page(
            pdf,
            "Best Variant Per Metric",
            best_metric_table(report_csv),
            "ALTER is still strongest for accuracy/F1. Some BGA/METIS variants are competitive in AUC, but not consistently stronger in final classification.",
            font_size=9,
            scale_y=1.8,
        )

        add_image_page(
            pdf,
            BASE / "failure_analysis" / "ablation_scores.png",
            "Ablation Score Comparison",
            "This figure summarizes the main ablations. The key failure pattern is that adding METIS/BGA changes the representation but does not reliably improve all downstream metrics.",
        )

        add_image_page(
            pdf,
            BASE / "failure_analysis" / "learning_curves.png",
            "Learning Curves",
            "Learning curves help separate optimization failure from representation failure. Here, the model learns signal, but validation/test behavior suggests unstable generalization and class-boundary mismatch.",
        )

        add_table_page(
            pdf,
            "Top Attention ROIs",
            top_roi_table(top_roi_csv),
            "These are Craddock ROI indices with highest mean attention in the SoftBestAUC analysis. Anatomical mapping is needed before making final biological claims.",
            font_size=10,
            scale_y=1.5,
        )

        add_image_page(
            pdf,
            BASE / "failure_analysis" / "attention_rois" / "SoftBestAUC_attention_heatmap.png",
            "Attention Heatmap",
            "High-attention regions indicate where the model focuses after BGA/METIS processing. This is useful for ROI-level failure analysis and biological interpretation.",
        )

        add_image_page(
            pdf,
            BASE / "alter" / "alter_bga_metis_architecture.png",
            "ALTER+BGA+METIS Architecture",
            "METIS defines graph-aware ROI groups; BGA performs intra-cluster and inter-cluster attention; ALTER then reduces node features to a graph-level vector and classifies ASD/control.",
        )

        add_image_page(
            pdf,
            BASE / "bga_metis_sample_comparison" / "graph_features" / "bga_to_metis_group_centroid_shift.png",
            "Graph-feature Shift: BGA to METIS",
            "This plot shows how much the graph-level representation moves after adding METIS. Large movement alone is not enough; the movement must align with the correct class boundary.",
        )

        add_image_page(
            pdf,
            BASE / "bga_metis_sample_comparison" / "graph_features" / "bga_correct_metis_wrong_feature_positions_4colors.png",
            "Where METIS Hurts Correct BGA Samples",
            "For samples where BGA is correct but METIS is wrong, the METIS representation moves away from the BGA position. This supports the failure explanation: METIS can distort useful graph-level features.",
        )

        add_image_page(
            pdf,
            BASE / "bga_metis_sample_comparison" / "graph_features" / "pairwise_group_centroid_distances.png",
            "Behavior-group Centroid Distances",
            "This plot compares graph-feature centroids across behavior groups. Large distance means the representation changed strongly; it does not automatically mean better classification.",
        )

        add_text_page(
            pdf,
            "Biological Interpretation",
            [
                (
                    "Why METIS can help",
                    "METIS groups ROIs using connectivity structure, so it is biologically more reasonable than purely sequential ROI patches. In principle, ROIs from the same functional system can be processed together.",
                ),
                (
                    "Why METIS can fail",
                    "Brain ROIs are not always members of only one system. Bridge regions may participate in default-mode, social, executive, or sensory systems. Hard METIS membership can trap such ROIs inside one cluster and suppress cross-network disease signal.",
                ),
                (
                    "ASD relevance",
                    "ASD is often associated with altered long-range and within-network connectivity, including social cognition, default-mode, temporal, frontal, executive, and sensory-motor systems. If METIS clusters average away the abnormal ROI or force bridge ROIs into one module, ASD signal can be diluted.",
                ),
            ],
        )

        add_text_page(
            pdf,
            "Answers to Guide's Six Questions",
            [
                (
                    "1. What variants were tested?",
                    "ALTER, ALTER+BGA, ALTER+BGA+METIS, Gate, NodeGate, DiseaseAwareGate, QualityGate, threshold tuning, soft METIS, and soft-METIS hyperparameter variants.",
                ),
                (
                    "2. Which ablations improved AUC, accuracy, F1?",
                    "Gate gave the strongest BGA/METIS AUC. Threshold and soft membership changed sensitivity/specificity balance, but ALTER still remained best for accuracy/F1.",
                ),
                (
                    "3. Do learning curves show overfitting or underfitting?",
                    "They suggest the model learns useful signal but generalizes weakly. This looks more like representation/class-boundary mismatch than simple underfitting.",
                ),
                (
                    "4. Which ROIs receive high attention?",
                    "Top ROI indices include 197, 172, 152, 13, 26, 166, 162, 39, 103, 84, 5, 190, 196, 167, and 164. These require anatomical mapping.",
                ),
                (
                    "5. Are these ROIs biologically meaningful for ASD?",
                    "Possibly, but final interpretation needs Craddock ROI-to-anatomy mapping. Meaningful ASD links should be checked against social, default-mode, executive, temporal, frontal, and sensory-motor networks.",
                ),
                (
                    "6. Where does BGA/METIS fail compared to ALTER?",
                    "It sometimes moves graph-level features strongly but not toward the correct class. Hard clustering and cluster averaging can dilute subtle disease ROIs and distort bridge-region information.",
                ),
            ],
        )

        add_text_page(
            pdf,
            "Recommended Next Steps",
            [
                (
                    "ROI mapping",
                    "Map top Craddock ROI indices to anatomical labels and functional networks. This is the most important next step for biological explanation.",
                ),
                (
                    "Ablation to run next",
                    "Run parallel fusion: preserve original ALTER features and add BGA/METIS as an auxiliary branch instead of replacing the transformer representation.",
                ),
                (
                    "Failure-case analysis",
                    "Compare attention and graph features for samples where ALTER is correct but BGA/METIS is wrong, separately for ASD and control.",
                ),
            ],
        )

    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report_csv",
        default=str(BASE / "alter_all_variants_single_split_and_cv10fold_report.csv"),
    )
    parser.add_argument(
        "--top_roi_csv",
        default=str(BASE / "failure_analysis" / "attention_rois" / "SoftBestAUC_top_rois.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(BASE / "failure_analysis" / "alter_bga_metis_failure_analysis_guide_report.pdf"),
    )
    args = parser.parse_args()
    output = make_report(args)
    print(f"Saved PDF report to {output}")


if __name__ == "__main__":
    main()
