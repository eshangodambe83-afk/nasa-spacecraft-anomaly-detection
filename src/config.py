"""Configuration parameters inspired by NASA JPL's Telemanom paper (Hundman et al., KDD 2018)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


@dataclass
class Config:
    # Data windowing
    l_s: int = 100              # Lookback sequence length (timesteps)
    n_predictions: int = 10     # Multi-step forecast horizon
    batch_size: int = 64

    # LSTM architecture
    hidden_size: int = 80       # Matches Telemanom default (80 units per layer)
    num_layers: int = 2         # 2 stacked LSTM layers
    dropout: float = 0.3

    # Training
    epochs: int = 12
    learning_rate: float = 1e-3
    val_split: float = 0.15
    patience: int = 4           # Early stopping patience
    seed: int = 42

    # Telemanom dynamic thresholding
    error_buffer: int = 100     # Buffer timesteps added around detected sequences
    window_size: int = 30       # Number of batches per dynamic threshold window (scaled for channel length)
    smoothing_perc: float = 0.05
    p: float = 0.13             # Minimum percent decrease between anomaly peaks for pruning
    z_min: float = 2.0
    z_max: float = 10.0
    z_step: float = 0.5

    # Default representative channels across both SMAP and MSL (mix of point & contextual anomalies)
    default_channels: List[str] = field(default_factory=lambda: [
        "P-1",    # SMAP - Power channel (contextual + point)
        "S-1",    # SMAP - Sensor channel
        "E-1",    # SMAP - Electrical/equipment channel
        "G-1",    # SMAP - SMAP channel
        "M-6",    # MSL (Curiosity) - Point/contextual anomaly
        "T-4",    # MSL (Curiosity) - Thermal/temperature channel
        "P-10",   # MSL (Curiosity) - Power channel
        "F-7",    # MSL (Curiosity) - Fault/contextual channel
    ])
