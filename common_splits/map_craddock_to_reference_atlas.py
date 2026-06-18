#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser(
        description=(
            "Map Craddock/CC200 parcels to approximate anatomical labels by voxel "
            "overlap with a labeled reference atlas."
        )
    )
    ap.add_argument("--craddock_nii", required=True, help="Path to Craddock atlas NIfTI")
    ap.add_argument("--reference_nii", required=True, help="Path to labeled reference atlas NIfTI")
    ap.add_argument(
        "--reference_labels_csv",
        required=True,
        help="CSV with at least columns: id,name",
    )
    ap.add_argument("--output_csv", required=True, help="Output CSV path")
    ap.add_argument(
        "--background_ids",
        default="0",
        help="Comma-separated label ids to ignore in the reference atlas (default: 0)",
    )
    return ap.parse_args()


def load_label_map(path: Path):
    label_map = {}
    with path.open() as f:
        reader = csv.DictReader(f)
        required = {"id", "name"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(f"{path} must contain columns: id,name")
        for row in reader:
            label_map[int(row["id"])] = row["name"]
    return label_map


def centroid_world(mask: np.ndarray, affine: np.ndarray):
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return (np.nan, np.nan, np.nan)
    ijk = coords.mean(axis=0)
    xyz = nib.affines.apply_affine(affine, ijk)
    return tuple(float(v) for v in xyz)


def main():
    args = parse_args()
    crad_path = Path(args.craddock_nii)
    ref_path = Path(args.reference_nii)
    label_csv = Path(args.reference_labels_csv)
    out_path = Path(args.output_csv)
    background_ids = {int(x) for x in args.background_ids.split(",") if x.strip()}

    crad_img = nib.load(str(crad_path))
    ref_img = nib.load(str(ref_path))

    crad = np.asanyarray(crad_img.dataobj)
    ref = np.asanyarray(ref_img.dataobj)

    if crad.shape != ref.shape:
        raise ValueError(
            f"Shape mismatch: Craddock shape {crad.shape} vs reference shape {ref.shape}. "
            "Resample one atlas to the other first."
        )

    if not np.allclose(crad_img.affine, ref_img.affine):
        raise ValueError(
            "Affine mismatch between Craddock and reference atlas. "
            "Resample one atlas to the other first."
        )

    label_map = load_label_map(label_csv)

    crad_ids = sorted(int(x) for x in np.unique(crad) if int(x) != 0)
    rows = []
    for rid in crad_ids:
        mask = crad == rid
        ref_vals = ref[mask].astype(int)
        ref_vals = ref_vals[~np.isin(ref_vals, list(background_ids))]
        voxel_count = int(mask.sum())

        overlap_counts = {}
        for ref_id in ref_vals:
            overlap_counts[ref_id] = overlap_counts.get(ref_id, 0) + 1
        overlap_sorted = sorted(overlap_counts.items(), key=lambda kv: kv[1], reverse=True)

        if overlap_sorted:
            top_id, top_count = overlap_sorted[0]
            top_name = label_map.get(top_id, f"label_{top_id}")
            top_frac = float(top_count / voxel_count)
            top3 = "; ".join(
                f"{label_map.get(i, f'label_{i}')}: {c / voxel_count:.3f}"
                for i, c in overlap_sorted[:3]
            )
        else:
            top_id = -1
            top_name = "no_overlap"
            top_frac = 0.0
            top3 = ""

        cx, cy, cz = centroid_world(mask, crad_img.affine)
        rows.append(
            {
                "craddock_roi_id": rid,
                "voxel_count": voxel_count,
                "centroid_x": cx,
                "centroid_y": cy,
                "centroid_z": cz,
                "best_reference_id": top_id,
                "best_reference_name": top_name,
                "best_overlap_fraction": top_frac,
                "top3_reference_labels": top3,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "craddock_roi_id",
                "voxel_count",
                "centroid_x",
                "centroid_y",
                "centroid_z",
                "best_reference_id",
                "best_reference_name",
                "best_overlap_fraction",
                "top3_reference_labels",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(out_path)


if __name__ == "__main__":
    main()
