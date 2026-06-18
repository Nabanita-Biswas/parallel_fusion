from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


YEO_7_LABELS = {
    0: "Background",
    1: "Visual",
    2: "Somatomotor",
    3: "Dorsal attention",
    4: "Ventral attention / salience",
    5: "Limbic",
    6: "Frontoparietal / control",
    7: "Default mode",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Map Craddock ROI indices to approximate anatomical labels and Yeo functional networks. "
            "This uses atlas-space overlap, so labels are approximate explanations for model attention."
        )
    )
    parser.add_argument(
        "--top_roi_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/failure_analysis/attention_rois/SoftBestAUC_top_rois.csv",
        help="CSV with roi_index column from attention analysis.",
    )
    parser.add_argument(
        "--output_csv",
        default="/home/user/ankit/Brain_graph1/ALTER/failure_analysis/attention_rois/SoftBestAUC_top_rois_anatomy.csv",
        help="Output mapped ROI CSV.",
    )
    parser.add_argument(
        "--data_dir",
        default="/home/user/ankit/Brain_graph1/atlas_cache",
        help="Directory for downloaded Nilearn atlases.",
    )
    parser.add_argument(
        "--craddock_key",
        default="scorr_mean",
        choices=["scorr_mean", "tcorr_mean", "random"],
        help="Craddock atlas family to use. ABIDE Craddock/CC200 is usually closest to scorr_mean.",
    )
    parser.add_argument(
        "--craddock_nii",
        default=None,
        help=(
            "Optional exact CC200/Craddock atlas NIfTI. Use this if you have the ABIDE/CPAC "
            "Craddock-200 atlas locally. This is preferred over downloading Nilearn's 43-map atlas."
        ),
    )
    parser.add_argument(
        "--target_parcels",
        type=int,
        default=200,
        help="Expected number of Craddock parcels used by the model.",
    )
    return parser.parse_args()


def require_neuro_packages() -> tuple[Any, Any, Any, Any]:
    try:
        import nibabel as nib
        from nilearn import datasets, image
        from scipy import ndimage
    except ImportError as exc:
        raise SystemExit(
            "Missing neuroimaging packages. Install them first:\n"
            "/home/user/miniconda3/envs/gnn310/bin/python -m pip install nilearn nibabel"
        ) from exc
    return nib, datasets, image, ndimage


def get_path(obj: Any) -> Any:
    if isinstance(obj, (list, tuple)):
        return get_path(obj[0])
    if isinstance(obj, Path):
        return str(obj)
    return obj


def atlas_paths(obj: Any, key: str) -> list[str]:
    value = obj[key] if isinstance(obj, dict) else getattr(obj, key)
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def load_data(nib: Any, path: Any) -> tuple[np.ndarray, Any]:
    img = nib.load(str(path)) if isinstance(path, (str, Path)) else path
    return np.asarray(img.dataobj), img


def nonzero_label_count(nib: Any, path: str) -> int:
    data, _ = load_data(nib, path)
    return int(len([x for x in np.unique(data.astype(int)) if x != 0]))


def choose_craddock_map(nib: Any, craddock: Any, key: str, target_parcels: int) -> str:
    candidates = atlas_paths(craddock, key)
    counts = [(path, nonzero_label_count(nib, path)) for path in candidates]
    return min(counts, key=lambda pc: abs(pc[1] - target_parcels))[0]


def infer_roi_label_offset(crad_labels: set[int], target_parcels: int) -> int:
    one_based = sum(1 for label in range(1, target_parcels + 1) if label in crad_labels)
    zero_based = sum(1 for label in range(target_parcels) if label in crad_labels)
    return 1 if one_based >= zero_based else 0


def centroid_xyz(nib: Any, mask: np.ndarray, affine: np.ndarray) -> tuple[float, float, float]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return (np.nan, np.nan, np.nan)
    ijk = coords.mean(axis=0)
    xyz = nib.affines.apply_affine(affine, ijk)
    return tuple(float(v) for v in xyz)


def top_overlap(mask: np.ndarray, ref_data: np.ndarray, labels: list[str], ignore_zero: bool = True) -> tuple[str, float, str]:
    vals = ref_data[mask].astype(int)
    if ignore_zero:
        vals = vals[vals != 0]
    if vals.size == 0:
        return "no_overlap", 0.0, ""

    ids, counts = np.unique(vals, return_counts=True)
    order = np.argsort(counts)[::-1]
    total = int(mask.sum())
    top_id = int(ids[order[0]])
    top_frac = float(counts[order[0]] / max(total, 1))

    def label_name(label_id: int) -> str:
        if 0 <= label_id < len(labels):
            return str(labels[label_id])
        return f"label_{label_id}"

    top3 = []
    for idx in order[:3]:
        label_id = int(ids[idx])
        top3.append(f"{label_name(label_id)}:{counts[idx] / max(total, 1):.3f}")
    return label_name(top_id), top_frac, "; ".join(top3)


def resample_ref(image: Any, source_img: Any, ref_img: Any) -> Any:
    return image.resample_to_img(source_img, ref_img, interpolation="nearest", force_resample=True, copy_header=True)


def main() -> None:
    args = parse_args()
    nib, datasets, image, _ndimage = require_neuro_packages()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    top_rois = pd.read_csv(args.top_roi_csv)
    if "roi_index" not in top_rois.columns:
        raise ValueError(f"{args.top_roi_csv} must contain roi_index column")

    if args.craddock_nii:
        craddock_path = str(Path(args.craddock_nii))
    else:
        craddock = datasets.fetch_atlas_craddock_2012(data_dir=str(data_dir))
        craddock_path = choose_craddock_map(nib, craddock, args.craddock_key, args.target_parcels)
    crad_data, crad_img = load_data(nib, craddock_path)
    crad_labels = set(int(v) for v in np.unique(crad_data.astype(int)) if int(v) != 0)
    roi_label_offset = infer_roi_label_offset(crad_labels, args.target_parcels)

    cortical = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm", data_dir=str(data_dir))
    subcortical = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm", data_dir=str(data_dir))
    yeo = datasets.fetch_atlas_yeo_2011(data_dir=str(data_dir))

    cort_img = resample_ref(image, get_path(cortical.maps), crad_img)
    sub_img = resample_ref(image, get_path(subcortical.maps), crad_img)
    yeo_map = getattr(yeo, "thick_7", None) or getattr(yeo, "maps")
    yeo_img = resample_ref(image, get_path(yeo_map), crad_img)

    cort_data = np.asarray(cort_img.dataobj)
    sub_data = np.asarray(sub_img.dataobj)
    yeo_data = np.asarray(yeo_img.dataobj)

    rows = []
    for row in top_rois.to_dict("records"):
        roi_index = int(row["roi_index"])
        craddock_label = roi_index + roi_label_offset

        mask = crad_data.astype(int) == craddock_label
        voxel_count = int(mask.sum())
        cx, cy, cz = centroid_xyz(nib, mask, crad_img.affine)

        cort_name, cort_frac, cort_top3 = top_overlap(mask, cort_data, list(cortical.labels))
        sub_name, sub_frac, sub_top3 = top_overlap(mask, sub_data, list(subcortical.labels))
        yeo_name, yeo_frac, yeo_top3 = top_overlap(mask, yeo_data, [YEO_7_LABELS[i] for i in range(8)])

        if sub_frac > cort_frac:
            best_anat = sub_name
            best_anat_frac = sub_frac
            best_anat_source = "Harvard-Oxford subcortical"
        else:
            best_anat = cort_name
            best_anat_frac = cort_frac
            best_anat_source = "Harvard-Oxford cortical"

        rows.append(
            {
                **row,
                "craddock_label_assumed": craddock_label,
                "voxel_count": voxel_count,
                "centroid_x": cx,
                "centroid_y": cy,
                "centroid_z": cz,
                "best_anatomical_label": best_anat,
                "best_anatomical_overlap_fraction": best_anat_frac,
                "best_anatomical_source": best_anat_source,
                "harvard_oxford_cortical_top3": cort_top3,
                "harvard_oxford_subcortical_top3": sub_top3,
                "yeo_7_network": yeo_name,
                "yeo_7_overlap_fraction": yeo_frac,
                "yeo_7_top3": yeo_top3,
                "craddock_atlas_file": craddock_path,
            }
        )

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved mapped ROI table to {out}")
    print(f"Craddock atlas used: {craddock_path}")
    print(f"ROI-to-atlas label offset used: +{roi_label_offset}")


if __name__ == "__main__":
    main()
