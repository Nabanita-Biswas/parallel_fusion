from pathlib import Path
import argparse
import csv

import numpy as np


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std if std != 0 else 1.0

    def transform(self, data):
        return (data - self.mean) / self.std


def load_site_ids(demographics_path: Path):
    with open(demographics_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([row["SITE_ID"] for row in rows], dtype=object)


def preprocess_abide_from_directory(dataset_path: Path):
    signal_path = dataset_path / "X.npz"
    label_path = dataset_path / "Y.npy"
    demographics_path = dataset_path / "demographics.csv"

    if not signal_path.exists():
        raise FileNotFoundError(f"Missing timeseries file: {signal_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file: {label_path}")
    if not demographics_path.exists():
        raise FileNotFoundError(f"Missing demographics file: {demographics_path}")

    signal_data = np.load(signal_path, allow_pickle=True)
    signal_keys = sorted(signal_data.files, key=lambda key: int(key.split("_")[1]))

    # One subject -> one (ROIs x timepoints) matrix.
    time_series = [signal_data[key].astype(np.float32) for key in signal_keys]

    # Match ALTER local preprocessing: truncate every subject to the minimum sequence length.
    min_length = min(sample.shape[1] for sample in time_series)
    final_timeseires = np.stack([sample[:, :min_length] for sample in time_series], axis=0)

    # Compute subject-level Pearson correlation matrices.
    corr = []
    for sample in final_timeseires:
        sample_corr = np.corrcoef(sample)
        corr.append(np.nan_to_num(sample_corr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
    final_pearson = np.stack(corr, axis=0)

    labels = np.load(label_path, allow_pickle=True).astype(np.float32)
    site = load_site_ids(demographics_path)

    if len(labels) != final_timeseires.shape[0]:
        raise ValueError("Label count does not match number of subjects in X.npz")
    if len(site) != final_timeseires.shape[0]:
        raise ValueError("demographics.csv row count does not match number of subjects in X.npz")

    # Match ALTER local preprocessing: standardize the ROI time-series tensor globally.
    scaler = StandardScaler(mean=np.mean(final_timeseires), std=np.std(final_timeseires))
    final_timeseires = scaler.transform(final_timeseires).astype(np.float32)

    return final_timeseires, final_pearson, labels, site


def main():
    parser = argparse.ArgumentParser(description="Standalone ABIDE preprocessing used by the local ALTER setup")
    parser.add_argument(
        "--dataset_path",
        type=Path,
        default=Path("/home/user/ankit/Brain_graph1/ABIDE_data/Craddock"),
        help="Path to an atlas folder containing X.npz, Y.npy, and demographics.csv",
    )
    parser.add_argument(
        "--save_bundle",
        type=Path,
        default=None,
        help="Optional output .npy path to save the preprocessed bundle",
    )
    args = parser.parse_args()

    final_timeseires, final_pearson, labels, site = preprocess_abide_from_directory(args.dataset_path)

    print(f"subjects: {final_timeseires.shape[0]}")
    print(f"nodes (ROIs): {final_timeseires.shape[1]}")
    print(f"timeseries length after truncation: {final_timeseires.shape[2]}")
    print(f"timeseries tensor shape: {final_timeseires.shape}")
    print(f"correlation tensor shape: {final_pearson.shape}")
    print(f"labels shape: {labels.shape}")
    print(f"unique sites: {len(np.unique(site))}")

    if args.save_bundle is not None:
        np.save(
            args.save_bundle,
            {
                "timeseires": final_timeseires,
                "corr": final_pearson,
                "label": labels,
                "site": site,
            },
            allow_pickle=True,
        )
        print(f"saved bundle: {args.save_bundle}")


if __name__ == "__main__":
    main()
