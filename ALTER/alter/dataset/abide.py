from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, open_dict

from .preprocess import StandardScaler

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None


def _load_legacy_abide_bundle(dataset_path: Path):
    data = np.load(dataset_path, allow_pickle=True).item()
    final_timeseires = data["timeseires"]
    final_pearson = data["corr"]
    labels = data["label"]
    site = data["site"]
    return final_timeseires, final_pearson, labels, site


def _load_abide_from_directory(dataset_path: Path):
    signal_path = dataset_path / "X.npz"
    label_path = dataset_path / "Y.npy"
    demographics_path = dataset_path / "demographics.csv"

    if not signal_path.exists():
        raise FileNotFoundError(f"Missing timeseries file: {signal_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file: {label_path}")
    if not demographics_path.exists():
        raise FileNotFoundError(f"Missing demographics file: {demographics_path}")
    if pd is None:
        raise ImportError("pandas is required to load ABIDE_data atlas folders")

    signal_data = np.load(signal_path, allow_pickle=True)
    signal_keys = sorted(signal_data.files, key=lambda key: int(key.split("_")[1]))
    time_series = [signal_data[key].astype(np.float32) for key in signal_keys]
    min_length = min(sample.shape[1] for sample in time_series)
    final_timeseires = np.stack([sample[:, :min_length] for sample in time_series], axis=0)

    corr = []
    for sample in final_timeseires:
        sample_corr = np.corrcoef(sample)
        corr.append(np.nan_to_num(sample_corr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
    final_pearson = np.stack(corr, axis=0)

    labels = np.load(label_path, allow_pickle=True).astype(np.float32)
    site = pd.read_csv(demographics_path)["SITE_ID"].to_numpy()

    if len(labels) != final_timeseires.shape[0]:
        raise ValueError("Label count does not match number of subjects in X.npz")
    if len(site) != final_timeseires.shape[0]:
        raise ValueError("demographics.csv row count does not match number of subjects in X.npz")

    return final_timeseires, final_pearson, labels, site


def load_abide_data(cfg: DictConfig):
    dataset_path = Path(cfg.dataset.path)
    if dataset_path.is_dir():
        final_timeseires, final_pearson, labels, site = _load_abide_from_directory(dataset_path)
    else:
        final_timeseires, final_pearson, labels, site = _load_legacy_abide_bundle(dataset_path)

    scaler = StandardScaler(mean=np.mean(
        final_timeseires), std=np.std(final_timeseires))

    final_timeseires = scaler.transform(final_timeseires)

    final_timeseires, final_pearson, labels = [torch.from_numpy(
        data).float() for data in (final_timeseires, final_pearson, labels)]

    with open_dict(cfg):

        cfg.dataset.node_sz, cfg.dataset.node_feature_sz = final_pearson.shape[1:]
        cfg.dataset.timeseries_sz = final_timeseires.shape[2]

    return final_timeseires, final_pearson, labels, site
