"""Evaluate the CPU baseline on all five participant-separated training folds."""

from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_predict

from tools.baseline import build_model, participant_folds
from tools.features import extract_features
from tools.uci_har import ACTIVITIES, load_split, open_dataset

LABELS = np.arange(1, len(ACTIVITIES) + 1)
FIGURE = Path(__file__).resolve().parents[1] / "docs" / "confusion.png"


def evaluate(
    X: np.ndarray, y: np.ndarray, subjects: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    folds = list(participant_folds(X, y, subjects))
    # Each fold gets a fresh pipeline. Results come back in original row order.
    predictions = cross_val_predict(build_model(), X, y, cv=folds)
    return predictions, [valid for _, valid in folds]


def ranked_pairs(counts: np.ndarray) -> list[tuple[int, int, int]]:
    """Rank distinct activity pairs by combined errors in both directions."""
    pairs = [(i, j, int(counts[i, j] + counts[j, i]))
             for i, j in combinations(range(len(counts)), 2)]
    return sorted(pairs, key=lambda pair: pair[2], reverse=True)


def plot_confusion(counts: np.ndarray) -> Figure:
    # Shade by row percentage so common classes don't dominate the chart.
    rates = counts / counts.sum(axis=1, keepdims=True)
    fig = Figure(figsize=(9, 6))
    ax = fig.subplots()
    fig.subplots_adjust(left=.18, right=.98, bottom=.14, top=.79)
    fig.text(.04, .925, "Activity predictions across five folds", size=19,
             weight="bold", color="#182d44")
    fig.text(.04, .87, "UCI HAR training windows   /   Rows show actual activity, "
             "columns show the prediction", color="#526579")
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ACTIVITIES)), ACTIVITIES)
    ax.set_yticks(range(len(ACTIVITIES)), ACTIVITIES)
    ax.tick_params(top=False, labeltop=True, bottom=False, labelbottom=False, length=0, pad=8)
    ax.spines[:].set_visible(False)
    for (i, j), count in np.ndenumerate(counts):
        color = "white" if rates[i, j] > .5 else "#182d44"
        ax.text(j, i, f"{count:,}" if count else "·", ha="center", va="center",
                color=color, size=13, weight="bold" if i == j else "normal")
    fig.text(.04, .055, "Numbers count windows. Shading shows the fraction of "
             "each row. A dot means zero.", color="#526579")
    return fig


def report_results(
    y: np.ndarray, predictions: np.ndarray, subjects: np.ndarray, folds: list[np.ndarray]
) -> np.ndarray:
    """Print the same validation metrics for either classifier."""
    for number, valid in enumerate(folds, start=1):
        actual, predicted = y[valid], predictions[valid]
        accuracy = np.mean(actual == predicted)
        macro = f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0)
        i, j, errors = ranked_pairs(confusion_matrix(actual, predicted, labels=LABELS))[0]
        print(f"Fold {number} {np.unique(subjects[valid])} | {len(valid)} windows | "
              f"accuracy {accuracy:.2%} | macro-F1 {macro:.4f} | "
              f"most confused: {ACTIVITIES[i]} / {ACTIVITIES[j]} ({errors})")

    counts = confusion_matrix(y, predictions, labels=LABELS)
    print(f"\nPooled: {counts.trace()}/{len(y)} correct, {len(predictions)/len(y):.0%} coverage")
    print(classification_report(y, predictions, labels=LABELS, target_names=ACTIVITIES,
                                digits=4, zero_division=0))
    for i, j, errors in ranked_pairs(counts)[:3]:
        print(f"{ACTIVITIES[i]} / {ACTIVITIES[j]}: {errors} errors "
              f"({counts[i, j]} forward, {counts[j, i]} reverse)")
    return counts


def main() -> None:
    with open_dataset() as dataset:
        windows, y, subjects = load_split(dataset, "train")
    predictions, folds = evaluate(extract_features(windows), y, subjects)
    counts = report_results(y, predictions, subjects, folds)
    plot_confusion(counts).savefig(FIGURE, dpi=150)
    print("Confusion matrix saved to docs/confusion.png")


if __name__ == "__main__":
    main()
