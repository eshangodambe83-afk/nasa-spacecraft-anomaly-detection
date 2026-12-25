"""Train and evaluate LSTM + Telemanom anomaly detection on NASA JPL SMAP & MSL telemetry."""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from config import Config, DATA_DIR, OUTPUTS_DIR
from data_loader import (
    TelemetryWindowDataset,
    get_dataset_summary,
    load_channel,
    load_labels,
    resolve_data_dirs,
)
from model import SpacecraftLSTM, get_device
from thresholding import compute_smoothed_errors, detect_anomalies, evaluate_sequences
from visualize import plot_channel_result, plot_dataset_overview, plot_metrics_summary


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_channel_model(
    train_data: np.ndarray,
    cfg: Config,
    device: torch.device,
) -> tuple[SpacecraftLSTM, List[float], List[float]]:
    """Train a 2-layer LSTM forecaster on a single spacecraft channel."""
    dataset = TelemetryWindowDataset(train_data, l_s=cfg.l_s, n_predictions=cfg.n_predictions)
    n_total = len(dataset)
    n_val = max(1, int(n_total * cfg.val_split))
    n_train = n_total - n_val

    # Chronological split (avoids temporal leakage between train and val windows)
    train_ds = Subset(dataset, range(0, n_train))
    val_ds = Subset(dataset, range(n_train, n_total))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    input_size = train_data.shape[1] if train_data.ndim > 1 else 1
    model = SpacecraftLSTM(
        input_size=input_size,
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        n_predictions=cfg.n_predictions,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    no_improve = 0
    train_losses, val_losses = [], []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += loss.item() * len(x)
        train_loss = running / n_train

        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x)
                val_running += criterion(preds, y).item() * len(x)
        val_loss = val_running / n_val

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, train_losses, val_losses


def predict_channel(
    model: SpacecraftLSTM,
    test_data: np.ndarray,
    cfg: Config,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 1-step-ahead aligned predictions (first horizon value) on test telemetry."""
    test_ds = TelemetryWindowDataset(test_data, l_s=cfg.l_s, n_predictions=cfg.n_predictions)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size * 2, shuffle=False)

    preds_list, trues_list = [], []
    model.eval()
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            out = model(x).cpu().numpy()
            preds_list.append(out[:, 0])
            trues_list.append(y.numpy()[:, 0])

    return np.concatenate(trues_list), np.concatenate(preds_list)


def run_pipeline(channels: List[str], epochs: int, save_models: bool = True) -> None:
    cfg = Config(epochs=epochs)
    set_seed(cfg.seed)
    device = get_device()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    models_dir = OUTPUTS_DIR / "models"
    if save_models:
        models_dir.mkdir(parents=True, exist_ok=True)

    train_dir, test_dir, labels_path = resolve_data_dirs(DATA_DIR)
    labels_df = load_labels(labels_path)
    summary = get_dataset_summary(labels_df, train_dir, test_dir)

    print(f"Device: {device}")
    print("Dataset Summary:")
    for sc, info in summary.items():
        print(
            f"  {sc}: {info['num_channels']} channels, "
            f"{info['total_anomalies']} expert-labeled anomalies, "
            f"{info['total_test_timesteps']:,} test timesteps "
            f"(median {info['median_features']} features/channel)"
        )

    plot_dataset_overview(labels_df, OUTPUTS_DIR / "dataset_summary.png")

    results: List[Dict] = []
    label_map = {row["chan_id"]: row for _, row in labels_df.iterrows()}

    for ch in channels:
        if ch not in label_map:
            print(f"[SKIP] Unknown channel: {ch}")
            continue

        row = label_map[ch]
        spacecraft = row["spacecraft"]
        true_seqs = row["anomaly_sequences"]

        t0 = time.time()
        train_data, test_data = load_channel(ch, train_dir, test_dir)
        model, train_losses, val_losses = train_channel_model(train_data, cfg, device)
        y_true, y_pred = predict_channel(model, test_data, cfg, device)

        # Compute smoothed errors & dynamic threshold
        smoothing_window = max(20, int(len(y_true) * cfg.smoothing_perc * 0.25))
        e_s = compute_smoothed_errors(y_true, y_pred, smoothing_window=smoothing_window)

        window_len = max(1000, min(len(e_s), cfg.batch_size * cfg.window_size))
        pred_seqs_rel, thresholds = detect_anomalies(
            e_s=e_s,
            window_len=window_len,
            error_buffer=cfg.error_buffer,
            p=cfg.p,
            z_min=cfg.z_min,
            z_max=cfg.z_max,
            z_step=cfg.z_step,
        )

        # Shift predicted sequences by lookback offset l_s to align with original test indices
        pred_seqs_abs = [(s + cfg.l_s, e + cfg.l_s) for s, e in pred_seqs_rel]
        metrics = evaluate_sequences(true_seqs, pred_seqs_abs)
        elapsed = time.time() - t0
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

        if save_models:
            torch.save(model.state_dict(), models_dir / f"{ch}_lstm.pt")

        plot_channel_result(
            channel_id=ch,
            spacecraft=spacecraft,
            y_true=y_true,
            y_pred=y_pred,
            e_s=e_s,
            thresholds=thresholds,
            true_seqs=true_seqs,
            pred_seqs=pred_seqs_rel,
            metrics=metrics,
            offset=cfg.l_s,
            output_path=OUTPUTS_DIR / f"anomaly_{ch}.png",
        )

        entry = {
            "channel_id": ch,
            "spacecraft": spacecraft,
            "anomaly_class": row["class"],
            "train_steps": int(len(train_data)),
            "test_steps": int(len(test_data)),
            "n_features": int(train_data.shape[1]),
            "epochs_run": len(train_losses),
            "best_val_mse": round(min(val_losses), 5),
            "test_rmse": round(rmse, 4),
            "num_true_anomalies": len(true_seqs),
            "num_pred_anomalies": len(pred_seqs_abs),
            "pred_sequences": pred_seqs_abs,
            "true_sequences": true_seqs,
            "elapsed_sec": round(elapsed, 1),
            **metrics,
        }
        results.append(entry)
        print(
            f"[{ch:4s} | {spacecraft:4s}] epochs={len(train_losses):2d} rmse={rmse:.4f} | "
            f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} | "
            f"P={metrics['precision']:.2f} R={metrics['recall']:.2f} F1={metrics['f1']:.2f} "
            f"({elapsed:.1f}s)"
        )

    results_df = pd.DataFrame(results)
    csv_cols = [c for c in results_df.columns if c not in ("pred_sequences", "true_sequences")]
    results_df[csv_cols].to_csv(OUTPUTS_DIR / "metrics.csv", index=False)

    total_tp = int(results_df["tp"].sum())
    total_fp = int(results_df["fp"].sum())
    total_fn = int(results_df["fn"].sum())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    summary_payload = {
        "device": str(device),
        "dataset": summary,
        "micro_metrics": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": round(micro_p, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
        },
        "channels": results,
    }
    with open(OUTPUTS_DIR / "results.json", "w") as f:
        json.dump(summary_payload, f, indent=2)

    plot_metrics_summary(results_df, OUTPUTS_DIR / "metrics_summary.png")

    print("\n=== Aggregate (Micro) Results ===")
    print(
        f"TP={total_tp}  FP={total_fp}  FN={total_fn}  |  "
        f"Precision={micro_p:.3f}  Recall={micro_r:.3f}  F1={micro_f1:.3f}"
    )
    print(f"Saved plots and metrics to: {OUTPUTS_DIR}")


def parse_args() -> argparse.Namespace:
    cfg = Config()
    parser = argparse.ArgumentParser(description="Spacecraft Anomaly Detection (NASA SMAP & MSL)")
    parser.add_argument(
        "--channels",
        nargs="+",
        default=cfg.default_channels,
        help="Channel IDs to train and evaluate (e.g., P-1 S-1 M-6).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=cfg.epochs,
        help="Max training epochs per channel.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run on all 82 channels in labeled_anomalies.csv.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.all:
        _, _, labels_path = resolve_data_dirs(DATA_DIR)
        all_channels = load_labels(labels_path)["chan_id"].tolist()
        run_pipeline(all_channels, epochs=args.epochs)
    else:
        run_pipeline(args.channels, epochs=args.epochs)
