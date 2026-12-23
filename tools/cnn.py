"""Train a small temporal convolutional network on UCI HAR sensor windows."""

import torch
from torch import nn

from tools.neural import run_experiment
from tools.uci_har import ACTIVITIES, CHANNELS, SAMPLES_PER_WINDOW


class ActivityCNN(nn.Module):
    """Classify activities from 128 ordered readings on six sensor channels."""

    def __init__(self) -> None:
        super().__init__()
        self.filters = nn.Sequential(
            nn.Conv1d(len(CHANNELS), 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 128 -> 64 time positions
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 64 -> 32
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.output = nn.Linear(64, len(ACTIVITIES))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        if windows.ndim != 3 or windows.shape[1:] != (SAMPLES_PER_WINDOW, len(CHANNELS)):
            raise ValueError("Expected windows in (batch, 128 samples, 6 channels) order")
        # Conv1d slides over the last axis. Keep each sensor's timeline intact.
        x = windows.transpose(1, 2).contiguous()
        features = self.filters(x)
        return self.output(features.mean(dim=2))  # Average over time, keep the batch.


if __name__ == "__main__":
    run_experiment(ActivityCNN)
