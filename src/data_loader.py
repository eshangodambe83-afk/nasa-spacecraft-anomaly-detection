"""Dataset loader and sliding-window utilities for NASA JPL SMAP & MSL telemetry."""

import ast
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def resolve_data_dirs(data_dir: Path) -> Tuple[Path, Path, Path]:
    """Locate train/, test/, and labeled_anomalies.csv inside data_dir (handles nested Kaggle layout)."""
    labels_path = data_dir / "labeled_anomalies.csv"
    if not labels_path.exists():
        nested_labels = data_dir / "data" / "labeled_anomalies.csv"
        if nested_labels.exists():
            labels_path = nested_labels

    candidates = [data_dir / "data", data_dir]
    for root in candidates:
        train_dir = root / "train"
        test_dir = root / "test"
        if train_dir.is_dir() and test_dir.is_dir():
            return train_dir, test_dir, labels_path

    raise FileNotFoundError(
        f"Could not find train/ and test/ directories inside {data_dir}. "
        "Please ensure the SMAP/MSL dataset has been extracted."
    )


def load_labels(labels_path: Path) -> pd.DataFrame:
    """Load and parse labeled_anomalies.csv from NASA JPL Telemanom."""
    df = pd.read_csv(labels_path)
    df["anomaly_sequences"] = df["anomaly_sequences"].apply(ast.literal_eval)
    df["num_anomalies"] = df["anomaly_sequences"].apply(len)
    return df


def load_channel(
    channel_id: str,
    train_dir: Path,
    test_dir: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load train and test telemetry arrays for a given channel ID."""
    train = np.load(train_dir / f"{channel_id}.npy").astype(np.float32)
    test = np.load(test_dir / f"{channel_id}.npy").astype(np.float32)
    return train, test


def get_dataset_summary(labels_df: pd.DataFrame, train_dir: Path, test_dir: Path) -> Dict:
    """Compute basic statistics for the SMAP and MSL datasets."""
    summary = {}
    for spacecraft in ["SMAP", "MSL"]:
        sub = labels_df[labels_df["spacecraft"] == spacecraft]
        n_features = []
        for ch in sub["chan_id"]:
            path = train_dir / f"{ch}.npy"
            if path.exists():
                arr = np.load(path, mmap_mode="r")
                n_features.append(arr.shape[1] if arr.ndim > 1 else 1)
        summary[spacecraft] = {
            "num_channels": int(len(sub)),
            "total_anomalies": int(sub["num_anomalies"].sum()),
            "total_test_timesteps": int(sub["num_values"].sum()),
            "median_features": int(np.median(n_features)) if n_features else 0,
        }
    return summary


class TelemetryWindowDataset(Dataset):
    """Sliding-window dataset predicting future values of feature 0 (the target telemetry channel)."""

    def __init__(self, data: np.ndarray, l_s: int, n_predictions: int):
        if data.ndim == 1:
            data = data[:, np.newaxis]
        self.data = data.astype(np.float32)
        self.l_s = l_s
        self.n_predictions = n_predictions
        self.max_start = len(self.data) - self.l_s - self.n_predictions + 1
        if self.max_start <= 0:
            raise ValueError(
                f"Time series too short ({len(self.data)}) for l_s={l_s}, n_predictions={n_predictions}."
            )

    def __len__(self) -> int:
        return self.max_start

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.l_s]
        y = self.data[idx + self.l_s : idx + self.l_s + self.n_predictions, 0]
        return torch.from_numpy(x), torch.from_numpy(y)
