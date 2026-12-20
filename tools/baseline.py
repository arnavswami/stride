"""Fit and inspect one participant-separated split of the UCI HAR training data."""

from collections.abc import Iterator

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tools.features import FEATURE_NAMES, extract_features
from tools.uci_har import ACTIVITIES, load_split, open_dataset


def build_model() -> Pipeline:
    """Keep learned scaling parameters and classifier weights together."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(solver="lbfgs", alpha=1.0, max_iter=1000)),
    ])


def participant_folds(
    X: np.ndarray, y: np.ndarray, subjects: np.ndarray
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    return GroupKFold(n_splits=5).split(X, y, groups=subjects)


def fit_first_fold(
    X: np.ndarray, y: np.ndarray, subjects: np.ndarray
) -> tuple[Pipeline, np.ndarray, np.ndarray]:
    """Return the model and row indices for the first of five grouped splits."""
    train, valid = next(participant_folds(X, y, subjects))
    model = build_model()
    model.fit(X[train], y[train])
    return model, train, valid


def main() -> None:
    with open_dataset() as dataset:
        windows, y, subjects = load_split(dataset, "train")
    X = extract_features(windows)
    model, train, valid = fit_first_fold(X, y, subjects)
    print(f"Fit: {len(train)} windows from {len(np.unique(subjects[train]))} people")
    print(f"Validation: {len(valid)} windows from participants {np.unique(subjects[valid])}")

    # Keep a two-dimensional input for scikit-learn, even for one example.
    row = X[valid[:1]]
    scaler = model.named_steps["scale"]
    j = FEATURE_NAMES.index("total_acc_x_std")
    print(f"First validation window, {FEATURE_NAMES[j]} (g)")
    print(f"({row[0, j]:.6f} - {scaler.mean_[j]:.6f}) / {scaler.scale_[j]:.6f}"
          f" = {scaler.transform(row)[0, j]:.4f}")

    scores = model.decision_function(row)[0]
    probabilities = model.predict_proba(row)[0]
    print(f"{'Activity':<14} {'Score':>8} {'Probability':>12}")
    for label, score, probability in zip(model.classes_, scores, probabilities, strict=True):
        print(f"{ACTIVITIES[label - 1]:<14} {score:8.3f} {probability:12.2%}")

    predictions = model.predict(X[valid])
    print(f"Predicted: {ACTIVITIES[predictions[0] - 1]} | Actual: {ACTIVITIES[y[valid[0]] - 1]}")
    correct = np.count_nonzero(predictions == y[valid])
    print(f"First-fold validation accuracy: {correct}/{len(valid)} ({correct / len(valid):.2%})")


if __name__ == "__main__":
    main()
