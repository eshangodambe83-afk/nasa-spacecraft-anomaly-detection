"""Nonparametric dynamic thresholding and sequence-level evaluation (Telemanom, Hundman et al. 2018)."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def compute_smoothed_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    smoothing_window: int,
) -> np.ndarray:
    """Compute EWMA-smoothed absolute prediction errors."""
    raw_errors = np.abs(y_true - y_pred)
    span = max(2, smoothing_window)
    smoothed = pd.Series(raw_errors).ewm(span=span, adjust=False).mean().to_numpy()
    return smoothed


def find_epsilon(
    e_s: np.ndarray,
    z_min: float = 2.0,
    z_max: float = 10.0,
    z_step: float = 0.5,
) -> float:
    """Find the dynamic error threshold epsilon maximizing Telemanom's anomaly separation metric."""
    mean_e = float(np.mean(e_s))
    std_e = float(np.std(e_s))
    if std_e < 1e-8:
        return mean_e + 1e-3

    best_score = -1.0
    best_epsilon = mean_e + z_max * std_e

    for z in np.arange(z_min, z_max + 1e-6, z_step):
        eps = mean_e + z * std_e
        above = e_s > eps
        if not np.any(above) or np.all(above):
            continue

        below = ~above
        mean_below = float(np.mean(e_s[below]))
        std_below = float(np.std(e_s[below]))

        # Count contiguous anomalous sequences
        changes = np.diff(above.astype(int), prepend=0, append=0)
        n_seqs = int(np.sum(changes == 1))
        n_anom = int(np.sum(above))

        delta_mean = (mean_e - mean_below) / (mean_e + 1e-8)
        delta_std = (std_e - std_below) / (std_e + 1e-8)
        score = (delta_mean + delta_std) / (n_anom + n_seqs ** 2 + 1e-8)

        if score > best_score:
            best_score = score
            best_epsilon = float(eps)

    return best_epsilon


def group_anomalous_sequences(
    indices: np.ndarray,
    error_buffer: int,
    max_len: int,
) -> List[Tuple[int, int]]:
    """Group nearby anomalous indices into buffered [start, end] sequences."""
    if len(indices) == 0:
        return []

    sequences: List[Tuple[int, int]] = []
    start = max(0, int(indices[0]) - error_buffer)
    end = min(max_len - 1, int(indices[0]) + error_buffer)

    for idx in indices[1:]:
        idx_start = max(0, int(idx) - error_buffer)
        idx_end = min(max_len - 1, int(idx) + error_buffer)
        if idx_start <= end:
            end = max(end, idx_end)
        else:
            sequences.append((start, end))
            start, end = idx_start, idx_end

    sequences.append((start, end))
    return sequences


def prune_anomalies(
    e_s: np.ndarray,
    sequences: List[Tuple[int, int]],
    p: float = 0.13,
) -> List[Tuple[int, int]]:
    """Prune false-positive anomaly sequences matching Telemanom's descending peak-drop rule.

    Sort candidate sequences by their peak smoothed error (descending) and append the maximum
    non-anomalous error as the baseline. Walk from the top peak down: keep sequences only while
    their peak stands out significantly above lower peaks (at least a fraction `p` drop).
    """
    if not sequences:
        return []

    e_max_seq = [(seq, float(np.max(e_s[seq[0] : seq[1] + 1]))) for seq in sequences]
    anom_mask = np.zeros(len(e_s), dtype=bool)
    for s, e in sequences:
        anom_mask[s : e + 1] = True
    normal_vals = e_s[~anom_mask]
    normal_max = float(np.max(normal_vals)) if len(normal_vals) > 0 else 0.0

    # Sort descending by peak error
    e_max_seq.sort(key=lambda item: item[1], reverse=True)
    values = [item[1] for item in e_max_seq] + [normal_max]

    # Walk from highest peak downward; track the lowest kept index where a >= p drop occurs.
    # Only consider drops within the upper portion (so tiny noise peaks don't rescue themselves).
    max_anom = values[0]
    if max_anom <= 1e-8 or (max_anom - normal_max) / max_anom < p:
        return []

    # Check consecutive percent decreases from the top down; if peak i drops by >= p to peak i+1
    # AND peak i is clearly above normal_max, mark i as a boundary. We prefer the highest clean split.
    keep_count = 0
    for i in range(len(e_max_seq)):
        pct_drop_next = (values[i] - values[i + 1]) / (values[i] + 1e-8)
        pct_above_normal = (values[i] - normal_max) / (values[i] + 1e-8)
        if pct_drop_next >= p and pct_above_normal >= p:
            keep_count = i + 1
            break
        if pct_above_normal < p:
            break

    # If no sharp drop separated the top peaks from each other, keep all peaks clearly above normal
    if keep_count == 0:
        for i in range(len(e_max_seq)):
            if (values[i] - normal_max) / (values[i] + 1e-8) >= p:
                keep_count = i + 1
            else:
                break

    pruned = [item[0] for item in e_max_seq[:keep_count]]
    pruned.sort(key=lambda seq: seq[0])
    return pruned


def detect_anomalies(
    e_s: np.ndarray,
    window_len: int = 2100,
    error_buffer: int = 100,
    p: float = 0.13,
    z_min: float = 2.0,
    z_max: float = 10.0,
    z_step: float = 0.5,
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Run sliding-window dynamic thresholding over smoothed errors.

    Returns:
        sequences: List of (start, end) anomaly intervals (relative to e_s).
        thresholds: Per-timestep dynamic threshold array aligned with e_s.
    """
    n = len(e_s)
    thresholds = np.zeros(n, dtype=np.float32)
    anomalous_indices: List[int] = []

    step = max(1, window_len // 2)
    if n <= window_len:
        eps = find_epsilon(e_s, z_min, z_max, z_step)
        thresholds[:] = eps
        anomalous_indices.extend(np.where(e_s > eps)[0].tolist())
    else:
        counts = np.zeros(n, dtype=np.float32)
        for start in range(0, n, step):
            end = min(n, start + window_len)
            if end - start < max(50, window_len // 4):
                continue
            eps = find_epsilon(e_s[start:end], z_min, z_max, z_step)
            thresholds[start:end] += eps
            counts[start:end] += 1.0
            local_hits = np.where(e_s[start:end] > eps)[0] + start
            anomalous_indices.extend(local_hits.tolist())

        # Fill uncovered tail if any
        uncovered = counts == 0
        if np.any(uncovered):
            last_valid = thresholds[~uncovered][-1] / counts[~uncovered][-1]
            thresholds[uncovered] = last_valid
            counts[uncovered] = 1.0
        thresholds = thresholds / counts

    unique_hits = np.array(sorted(set(anomalous_indices)), dtype=int)
    raw_sequences = group_anomalous_sequences(unique_hits, error_buffer=error_buffer, max_len=n)
    pruned_sequences = prune_anomalies(e_s, raw_sequences, p=p)
    return pruned_sequences, thresholds


def evaluate_sequences(
    true_seqs: List[List[int]],
    pred_seqs: List[Tuple[int, int]],
) -> Dict[str, float]:
    """Sequence-level evaluation matching NASA JPL Telemanom criteria.

    A true anomaly is a TP if it overlaps with at least one predicted anomaly sequence.
    A predicted sequence is a FP if it does not overlap with any true anomaly sequence.
    """
    def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        return a[0] <= b[1] and b[0] <= a[1]

    matched_true = set()
    fp = 0
    for p_seq in pred_seqs:
        hit = False
        for t_idx, t_seq in enumerate(true_seqs):
            if overlaps(p_seq, (t_seq[0], t_seq[1])):
                matched_true.add(t_idx)
                hit = True
        if not hit:
            fp += 1

    tp = len(matched_true)
    fn = len(true_seqs) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
