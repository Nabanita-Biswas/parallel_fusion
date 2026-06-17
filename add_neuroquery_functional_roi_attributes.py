#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import image
from neuroquery import NeuroQueryModel, fetch_neuroquery_model


DEFAULT_TERMS = [
    "social cognition",
    "theory of mind",
    "face perception",
    "emotion",
    "emotional processing",
    "reward",
    "motivation",
    "anxiety",
    "autism",
    "language",
    "speech",
    "semantic processing",
    "reading",
    "auditory processing",
    "visual processing",
    "visual attention",
    "motion perception",
    "sensorimotor",
    "motor control",
    "hand movement",
    "somatosensory",
    "pain",
    "working memory",
    "episodic memory",
    "memory retrieval",
    "learning",
    "attention",
    "selective attention",
    "sustained attention",
    "executive control",
    "cognitive control",
    "inhibition",
    "response inhibition",
    "conflict monitoring",
    "decision making",
    "planning",
    "task switching",
    "salience",
    "default mode",
    "self referential",
    "mentalizing",
    "resting state",
    "frontoparietal",
    "dorsal attention",
    "ventral attention",
    "limbic",
    "hippocampus",
    "amygdala",
    "prefrontal cortex",
    "orbitofrontal cortex",
    "anterior cingulate",
    "posterior cingulate",
    "precuneus",
    "insula",
    "temporal lobe",
    "parietal cortex",
    "occipital cortex",
    "cerebellum",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add NeuroQuery-derived functional keywords/descriptions to ROI anatomy attributes."
    )
    parser.add_argument(
        "--anatomy_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/failure_analysis/attention_rois/SoftBestAUC_all_200_rois_anatomy.csv",
    )
    parser.add_argument(
        "--roi_atlas",
        default="/home/user/ankit/Brain_graph1/atlas_cache/ADHD200_parcellations/ADHD200_parcellate_200.nii.gz",
    )
    parser.add_argument(
        "--neuroquery_dir",
        default="/home/user/ankit/Brain_graph1/atlas_cache/neuroquery",
    )
    parser.add_argument(
        "--output_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/failure_analysis/attention_rois/SoftBestAUC_all_200_rois_functional_attributes.csv",
    )
    parser.add_argument(
        "--output_jsonl",
        default="/home/user/ankit/Brain_graph1/ALTER/failure_analysis/attention_rois/SoftBestAUC_all_200_roi_functional_text_attributes.jsonl",
    )
    parser.add_argument("--top_terms", type=int, default=5)
    parser.add_argument("--terms_file", default=None, help="Optional one-term-per-line query list.")
    return parser.parse_args()


def load_terms(path: str | None) -> list[str]:
    if path is None:
        return DEFAULT_TERMS
    terms = []
    with Path(path).open() as f:
        for line in f:
            term = line.strip()
            if term and not term.startswith("#"):
                terms.append(term)
    if not terms:
        raise ValueError(f"No usable terms found in {path}")
    return terms


def safe_float(value: Any, default: float = np.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def roi_means(data: np.ndarray, labels: np.ndarray, roi_labels: list[int]) -> dict[int, float]:
    means = {}
    for label in roi_labels:
        vals = data[labels == label]
        vals = vals[np.isfinite(vals)]
        means[label] = float(vals.mean()) if vals.size else float("nan")
    return means


def describe_functional(row: pd.Series, top_terms: list[tuple[str, float]]) -> str:
    roi = int(row["roi_index"])
    atlas_label = int(row["craddock_label_assumed"])
    anatomy = str(row.get("best_anatomical_label") or "unlabeled")
    yeo = str(row.get("yeo_7_network") or "unlabeled")
    ranked = ", ".join(f"{term} ({score:.3f})" for term, score in top_terms)
    if not ranked:
        ranked = "no positive NeuroQuery term-map overlap"
    return (
        f"ROI {roi} (atlas label {atlas_label}) approximately overlaps {anatomy}; "
        f"Yeo 7-network annotation is {yeo}. NeuroQuery-derived functional keywords "
        f"with strongest mean z-map overlap are: {ranked}. These are literature-derived "
        f"functional associations, not definitive task labels."
    )


def main() -> None:
    args = parse_args()
    terms = load_terms(args.terms_file)

    anatomy = pd.read_csv(args.anatomy_csv)
    roi_img = nib.load(args.roi_atlas)
    roi_labels_img = np.asarray(roi_img.dataobj).astype(int)
    atlas_labels = [int(x) for x in anatomy["craddock_label_assumed"]]

    model_dir = fetch_neuroquery_model(data_dir=args.neuroquery_dir)
    encoder = NeuroQueryModel.from_data_dir(model_dir)

    term_scores: dict[str, dict[int, float]] = {}
    for term in terms:
        print(f"Scoring NeuroQuery term: {term}", flush=True)
        z_map = encoder(term)["z_map"]
        resampled = image.resample_to_img(
            z_map,
            roi_img,
            interpolation="continuous",
            force_resample=True,
            copy_header=True,
        )
        z_data = np.asarray(resampled.dataobj)
        term_scores[term] = roi_means(z_data, roi_labels_img, atlas_labels)

    enriched_rows = []
    for _, row in anatomy.iterrows():
        atlas_label = int(row["craddock_label_assumed"])
        scored_terms = []
        for term in terms:
            score = term_scores[term].get(atlas_label, float("nan"))
            if np.isfinite(score):
                scored_terms.append((term, float(score)))
        scored_terms.sort(key=lambda item: item[1], reverse=True)
        positive_terms = [(term, score) for term, score in scored_terms if score > 0]
        top_terms = positive_terms[: args.top_terms] or scored_terms[: args.top_terms]

        out = row.to_dict()
        out["neuroquery_top_terms"] = "; ".join(term for term, _ in top_terms)
        out["neuroquery_top_term_scores"] = "; ".join(f"{term}:{score:.6f}" for term, score in top_terms)
        out["functional_description"] = describe_functional(row, top_terms)
        out["functional_source"] = (
            "NeuroQuery z-map overlap using curated functional query terms; "
            "ROI scores are mean z values inside each atlas parcel."
        )
        enriched_rows.append(out)

    out_df = pd.DataFrame(enriched_rows)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    output_jsonl = Path(args.output_jsonl)
    with output_jsonl.open("w") as f:
        for row in enriched_rows:
            text = (
                f"{row['functional_description']} Attention rank: {row['rank']}; "
                f"attention strength: {row['attention_strength']}; centroid MNI: "
                f"({row['centroid_x']}, {row['centroid_y']}, {row['centroid_z']})."
            )
            payload = dict(row)
            payload["text"] = text
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    print(output_csv)
    print(output_jsonl)


if __name__ == "__main__":
    main()
