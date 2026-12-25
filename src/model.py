"""PyTorch LSTM forecasting model matching NASA JPL Telemanom architecture."""

import torch
import torch.nn as nn


def get_device() -> torch.device:
    """Select the fastest available accelerator (MPS on Apple Silicon, CUDA, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SpacecraftLSTM(nn.Module):
    """2-layer stacked LSTM predicting the next `n_predictions` telemetry values."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 80,
        num_layers: int = 2,
        dropout: float = 0.3,
        n_predictions: int = 10,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, n_predictions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        last_hidden = self.dropout(last_hidden)
        return self.head(last_hidden)
