"""Shared training and participant-grouped validation for Stride's PyTorch models."""

import argparse
from collections.abc import Callable
from typing import TypeVar

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from tools.baseline import participant_folds
from tools.check_device import BACKENDS, require_device
from tools.evaluate import report_results
from tools.uci_har import ACTIVITIES, load_split, open_dataset

SEED = 42
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
Model = TypeVar("Model", bound=nn.Module)


def _inputs(X: np.ndarray, scaler: StandardScaler, device: torch.device) -> torch.Tensor:
    """Scale the last axis, preserving the original window and sample order."""
    scaled = scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
    return torch.tensor(scaled, dtype=torch.float32, device=device)


def train_model(
    model_type: type[Model], X_train: np.ndarray, y_train: np.ndarray, *,
    device: torch.device, epochs: int = EPOCHS,
) -> tuple[Model, StandardScaler, list[float]]:
    """Train a fresh model on one fold of feature rows or raw sensor windows."""
    if epochs < 1 or len(X_train) != len(y_train) or len(y_train) == 0:
        raise ValueError("Expected positive epochs and matching nonempty training data")

    # Fit a mean and scale per feature (MLP) or per sensor channel (CNN).
    scaler = StandardScaler().fit(X_train.reshape(-1, X_train.shape[-1]))
    x = _inputs(X_train, scaler, device)
    # UCI labels are 1–6. Cross-entropy indexes the six logits from 0–5.
    targets = torch.tensor(y_train - 1, dtype=torch.long, device=device)

    torch.manual_seed(SEED)
    model = model_type().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses = []
    for _ in range(epochs):
        # Keep the original CPU shuffle sequence when moving a model to an accelerator.
        order = torch.randperm(len(x), device="cpu").to(device)
        total_loss = torch.zeros((), device=device)
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad()
            logits = model(x[batch])
            loss = criterion(logits, targets[batch])
            loss.backward()
            optimizer.step()

            # Weight the final partial batch correctly. Read back once per epoch.
            total_loss += loss.detach() * len(batch)
        losses.append(total_loss.item() / len(x))

    model.eval()
    return model, scaler, losses


@torch.inference_mode()
def predict_proba(model: nn.Module, scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    x = _inputs(X, scaler, device)
    probabilities = torch.softmax(model(x), dim=1).cpu().numpy()
    # An all-NaN row would otherwise become the first activity under argmax.
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Non-finite class probabilities during validation")
    return probabilities


def run_experiment(
    model_type: type[nn.Module], features: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    parser = argparse.ArgumentParser(description=model_type.__doc__)
    parser.add_argument("--device", choices=BACKENDS, default="cpu")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    try:
        device = require_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))

    with open_dataset() as dataset:
        windows, y, subjects = load_split(dataset, "train")
    X = windows if features is None else features(windows)
    predictions = np.zeros_like(y)  # Zero is outside the UCI label range.
    folds = []

    print(f"{model_type.__name__} | {device} | PyTorch {torch.__version__} | input {X.shape}")
    print(f"Epochs {args.epochs} | batch {BATCH_SIZE} | Adam lr {LEARNING_RATE} | seed {SEED}")
    for number, (train, valid) in enumerate(participant_folds(X, y, subjects), start=1):
        model, scaler, losses = train_model(
            model_type, X[train], y[train], device=device, epochs=args.epochs
        )
        probabilities = predict_proba(model, scaler, X[valid])
        predictions[valid] = probabilities.argmax(axis=1) + 1
        folds.append(valid)
        trend = f"{losses[0]:.4f}"
        if len(losses) > 1:
            trend += f" -> {losses[-1]:.4f}"
        print(f"Fold {number} training loss: {trend}", flush=True)

        if number == 1:
            print("First validation window, fold 1")
            for activity, probability in zip(ACTIVITIES, probabilities[0], strict=True):
                print(f"  {activity:<12} {probability:7.2%}")
            print(f"  Actual: {ACTIVITIES[y[valid[0]] - 1]}")

    if np.any(predictions == 0) or sum(map(len, folds)) != len(y):
        raise RuntimeError("Expected exactly one validation prediction per training window")
    report_results(y, predictions, subjects, folds)
