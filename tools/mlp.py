"""Train the 24 → 32 → 6 activity classifier on CPU, MPS or CUDA."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from tools.check_device import require_device
from tools.features import FEATURE_NAMES, extract_features
from tools.neural import EPOCHS, predict_proba as predict_proba, run_experiment, train_model
from tools.uci_har import ACTIVITIES


class ActivityMLP(nn.Module):
    """Classify activities from 24 per-window statistics."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(len(FEATURE_NAMES), 32)
        self.output = nn.Linear(32, len(ACTIVITIES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class scores. CrossEntropyLoss handles the softmax."""
        hidden = torch.relu(self.hidden(x))
        return self.output(hidden)


def train_mlp(
    X_train: np.ndarray, y_train: np.ndarray, *, epochs: int = EPOCHS, device: str = "cpu",
) -> tuple[ActivityMLP, StandardScaler, list[float]]:
    """Fit the original feature-based classifier on one training fold."""
    return train_model(ActivityMLP, X_train, y_train, epochs=epochs, device=require_device(device))


def main() -> None:
    run_experiment(ActivityMLP, extract_features)


if __name__ == "__main__":
    main()
