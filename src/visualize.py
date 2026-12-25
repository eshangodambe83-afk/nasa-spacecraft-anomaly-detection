"""Visualization helpers for NASA SMAP/MSL anomaly detection results."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_dataset_overview(labels_df: pd.DataFrame, output_path: Path) -> None:
    """Create a 2-panel summary chart of SMAP vs MSL channels and anomaly counts."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("NASA JPL Spacecraft Telemetry Dataset (SMAP & MSL)", fontsize=13, fontweight="bold")

    counts = labels_df.groupby("spacecraft").agg(
        channels=("chan_id", "count"),
        anomalies=("num_anomalies", "sum"),
    )
    colors = ["#2563eb", "#ea580c"]

    ax = axes[0]
    bars = ax.bar(counts.index, counts["channels"], color=colors, width=0.55, edgecolor="none")
    ax.set_title("Telemetry Channels")
    ax.set_ylabel("Number of channels")
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{int(bar.get_height())}", ha="center", va="bottom", fontweight="bold")

    ax = axes[1]
    bars = ax.bar(counts.index, counts["anomalies"], color=colors, width=0.55, edgecolor="none")
    ax.set_title("Expert-Labeled Anomalies")
    ax.set_ylabel("Total anomaly sequences")
    ax.grid(axis="y", alpha=0.3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{int(bar.get_height())}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_channel_result(
    channel_id: str,
    spacecraft: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    e_s: np.ndarray,
    thresholds: np.ndarray,
    true_seqs: List[List[int]],
    pred_seqs: List[Tuple[int, int]],
    metrics: Dict[str, float],
    offset: int,
    output_path: Path,
) -> None:
    """Plot 3-panel diagnostic for a single spacecraft channel."""
    t = np.arange(offset, offset + len(y_true))

    fig, axes = plt.subplots(3, 1, figsize=(13, 8.2), sharex=True)
    title = (
        f"{spacecraft} Channel {channel_id} — "
        f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} | "
        f"P={metrics['precision']:.2f} R={metrics['recall']:.2f} F1={metrics['f1']:.2f}"
    )
    fig.suptitle(title, fontsize=12.5, fontweight="bold")

    # Panel 1: Actual telemetry with ground truth vs detected regions
    ax = axes[0]
    ax.plot(t, y_true, color="#1e293b", lw=0.9, label="Actual telemetry")
    for i, (s, e) in enumerate(true_seqs):
        ax.axvspan(s, e, color="#ef4444", alpha=0.22, label="True anomaly (JPL)" if i == 0 else None)
    for i, (s, e) in enumerate(pred_seqs):
        ax.axvspan(offset + s, offset + e, color="#f59e0b", alpha=0.25, hatch="//",
                   label="Detected anomaly (LSTM)" if i == 0 else None)
    ax.set_ylabel("Normalized value")
    ax.set_title("Ground Truth vs. Detected Anomaly Regions", fontsize=10.5)
    ax.legend(loc="upper right", ncol=3, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel 2: Actual vs LSTM forecast
    ax = axes[1]
    ax.plot(t, y_true, color="#1e293b", lw=0.9, label="Actual")
    ax.plot(t, y_pred, color="#2563eb", lw=0.9, alpha=0.85, label="LSTM forecast")
    ax.set_ylabel("Normalized value")
    ax.set_title("Actual Telemetry vs. 2-Layer LSTM Forecast", fontsize=10.5)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel 3: Smoothed error vs dynamic threshold
    ax = axes[2]
    ax.plot(t, e_s, color="#0f766e", lw=1.0, label="EWMA smoothed |error|")
    ax.plot(t, thresholds, color="#dc2626", lw=1.2, linestyle="--", label="Dynamic threshold (ε)")
    for s, e in pred_seqs:
        ax.axvspan(offset + s, offset + e, color="#f59e0b", alpha=0.18)
    ax.set_ylabel("Smoothed error")
    ax.set_xlabel("Timestep")
    ax.set_title("Telemanom Nonparametric Dynamic Thresholding", fontsize=10.5)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_summary(results_df: pd.DataFrame, output_path: Path) -> None:
    """Plot per-channel Precision, Recall, and F1 scores."""
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(results_df))
    w = 0.26

    labels = [f"{r.channel_id}\n({r.spacecraft})" for r in results_df.itertuples()]
    ax.bar(x - w, results_df["precision"], width=w, color="#2563eb", label="Precision")
    ax.bar(x, results_df["recall"], width=w, color="#16a34a", label="Recall")
    ax.bar(x + w, results_df["f1"], width=w, color="#ea580c", label="F1 Score")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("LSTM + Telemanom Sequence-Level Detection Performance", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
