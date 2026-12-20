"""Train the 24 → 32 → 6 activity classifier on CPU."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from tools.baseline import participant_folds
from tools.evaluate import report_results
from tools.features import FEATURE_NAMES, extract_features
from tools.uci_har import ACTIVITIES, load_split, open_dataset

SEED = 42
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001


class ActivityMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(len(FEATURE_NAMES), 32)
        self.output = nn.Linear(32, len(ACTIVITIES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class scores. CrossEntropyLoss handles the softmax."""
        hidden = torch.relu(self.hidden(x))
        return self.output(hidden)


def train_mlp(
    X_train: np.ndarray, y_train: np.ndarray, *, epochs: int = EPOCHS
) -> tuple[ActivityMLP, StandardScaler, list[float]]:
    """Fit a fresh scaler and model using only this fold's training rows."""
    if epochs < 1 or len(X_train) != len(y_train) or len(y_train) == 0:
        raise ValueError("Expected positive epochs and matching nonempty training data")

    scaler = StandardScaler()
    x = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
    # UCI labels are 1–6. Cross-entropy indexes the six logits from 0–5.
    targets = torch.tensor(y_train - 1, dtype=torch.long)

    torch.manual_seed(SEED)
    model = ActivityMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    losses = []

    for _ in range(epochs):
        order = torch.randperm(len(x))
        total_loss = 0.0
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad()
            logits = model(x[batch])
            loss = criterion(logits, targets[batch])
            loss.backward()
            optimizer.step()

            # The last batch can be smaller, so weight each batch by its size.
            total_loss += loss.item() * len(batch)
        losses.append(total_loss / len(x))

    model.eval()
    return model, scaler, losses


@torch.inference_mode()
def predict_proba(model: ActivityMLP, scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    x = torch.tensor(scaler.transform(X), dtype=torch.float32)
    return torch.softmax(model(x), dim=1).numpy()


def main() -> None:
    with open_dataset() as dataset:
        windows, y, subjects = load_split(dataset, "train")
    X = extract_features(windows)
    predictions = np.empty_like(y)
    folds = []

    print(f"CPU MLP | epochs {EPOCHS} | batch {BATCH_SIZE} | Adam lr {LEARNING_RATE} | seed {SEED}")
    for number, (train, valid) in enumerate(participant_folds(X, y, subjects), start=1):
        model, scaler, losses = train_mlp(X[train], y[train])
        probabilities = predict_proba(model, scaler, X[valid])
        predictions[valid] = probabilities.argmax(axis=1) + 1
        folds.append(valid)
        print(f"Fold {number} training loss: {losses[0]:.4f} -> {losses[-1]:.4f}")

        if number == 1:
            print("First validation window, fold 1")
            for activity, probability in zip(ACTIVITIES, probabilities[0], strict=True):
                print(f"  {activity:<12} {probability:7.2%}")
            print(f"  Actual: {ACTIVITIES[y[valid[0]] - 1]}")

    report_results(y, predictions, subjects, folds)


if __name__ == "__main__":
    main()
