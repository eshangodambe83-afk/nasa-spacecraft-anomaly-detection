# Spacecraft Anomaly Detection (NASA SMAP & MSL)

An end-to-end **PyTorch LSTM + Telemanom nonparametric dynamic thresholding** pipeline for detecting real spacecraft telemetry anomalies from NASA's **SMAP** (Soil Moisture Active Passive) satellite and **Curiosity** rover (**MSL** — Mars Science Laboratory), with expert-labeled anomaly sequences from **NASA JPL**.

Inspired by Hundman et al. (KDD 2018), [*Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*](https://arxiv.org/abs/1802.04431).

## Dataset

- **Source:** NASA JPL SMAP & MSL telemetry dataset ([khundman/telemanom](https://github.com/khundman/telemanom), mirrored on [Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl))
- **SMAP:** 55 telemetry channels, 69 expert-labeled anomaly sequences, 444,035 test timesteps (median 25 features/channel: 1 target sensor + 24 one-hot command encodings)
- **MSL (Curiosity Rover):** 27 telemetry channels, 36 expert-labeled anomaly sequences, 73,729 test timesteps (median 55 features/channel: 1 target sensor + 54 one-hot command encodings)

## Architecture

1. **Sliding-Window Forecasting (`src/data_loader.py`):** Chronological 85/15 train/val split with lookback window `l_s = 100` timesteps and forecast horizon `n_predictions = 10`.
2. **2-Layer Stacked LSTM (`src/model.py`):** 80 hidden units per layer, dropout `0.3`, Adam optimizer (`lr = 1e-3`), gradient clipping (`1.0`), early stopping (`patience = 4`), auto-accelerated on Apple Silicon MPS / CUDA / CPU.
3. **Telemanom Dynamic Thresholding (`src/thresholding.py`):**
   - Exponentially weighted moving average (EWMA) smoothing of absolute forecast errors.
   - Sliding-window nonparametric threshold selection maximizing $(\Delta\mu/\mu + \Delta\sigma/\sigma) / (|e_a| + |E_{\text{seq}}|^2)$.
   - Anomaly sequence buffering (`error_buffer = 100`) and descending peak-drop false-positive pruning (`p = 0.13`).

## Project Structure

```text
spacecraft-anomaly-detection/
├── data/
│   ├── labeled_anomalies.csv
│   ├── train/                   # 82 .npy telemetry arrays
│   └── test/                    # 82 .npy telemetry arrays
├── outputs/
│   ├── models/                  # Saved PyTorch LSTM weights (.pt)
│   ├── dataset_summary.png
│   ├── metrics_summary.png
│   ├── anomaly_<channel>.png    # 3-panel diagnostic per channel
│   ├── metrics.csv
│   └── results.json
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── model.py
│   ├── thresholding.py
│   ├── visualize.py
│   └── train_eval.py
└── requirements.txt
```

## Results (8 Representative Channels — SMAP & MSL)

Run on Apple Silicon (`mps`), sequence-level overlap evaluation matching NASA JPL Telemanom criteria:

| Channel | Spacecraft | Anomaly Class | Test RMSE | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `P-1` | SMAP | contextual (×3) | 0.2154 | 0 | 0 | 3 | 0.00 | 0.00 | 0.00 |
| `S-1` | SMAP | point | 0.4908 | 1 | 0 | 0 | 1.00 | 1.00 | **1.00** |
| `E-1` | SMAP | contextual (×2) | 0.3232 | 1 | 0 | 1 | 1.00 | 0.50 | **0.67** |
| `G-1` | SMAP | contextual | 0.0836 | 0 | 0 | 1 | 0.00 | 0.00 | 0.00 |
| `M-6` | MSL | point | 39.4459 | 1 | 0 | 0 | 1.00 | 1.00 | **1.00** |
| `T-4` | MSL | point | 0.3031 | 0 | 0 | 1 | 0.00 | 0.00 | 0.00 |
| `P-10` | MSL | point | 0.6954 | 0 | 0 | 1 | 0.00 | 0.00 | 0.00 |
| `F-7` | MSL | contextual (×3) | 0.4798 | 3 | 2 | 0 | 0.60 | 1.00 | **0.75** |

- **Aggregate (Micro):** `TP=6`, `FP=2`, `FN=7` → **Precision = 0.750**, **Recall = 0.462**, **F1 = 0.571**

### Key Observations & Next Steps
- **High-precision pruning:** Fixing Telemanom's descending peak-drop pruning boosted micro **Precision from `0.368` → `0.750`** and **F1 from `0.438` → `0.571`** (`S-1` dropped from 7 false positives to 0).
- **Sustained regime shifts (`P-10`):** On `P-10`, the sensor drops permanently from `1.0` to `-0.7` after the labeled window; using a pre-anomaly or percentile baseline (instead of global `normal_max`) in pruning recovers `P-10` (`TP=1, FP=0`).
- **Full benchmark:** Run `--all` to evaluate all 82 channels across SMAP and MSL.

## Quickstart

```bash
cd "spacecraft-anomaly-detection"
.venv/bin/python src/train_eval.py
```

Custom channels or full 82-channel run:

```bash
.venv/bin/python src/train_eval.py --channels P-1 S-1 M-6 F-7 --epochs 20
.venv/bin/python src/train_eval.py --all --epochs 20
```
