"""Evaluate native inference on participant-held-out UCI HAR windows under packet loss."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.baseline import build_model, participant_folds
from tools.check_native import run_probe
from tools.export_model import export_model
from tools.features import extract_features
from tools.uci_har import load_split, open_dataset

SEED = 42
TRIALS = 5
# Loss probability, maximum delay (ms), exclusive deadline (ms).
CLEAN = (0.0, 0, 250)
LOSS = (0.1, 0, 250)
SHUFFLED = (0.1, 249, 250)
DELAYED = (0.1, 299, 250)
EXTENDED = (0.1, 299, 300)
OUTAGE = (1.0, 0, 250)
CASES = (CLEAN, LOSS, SHUFFLED, DELAYED, EXTENDED, OUTAGE)


def check_rows(rows: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Only fully delivered requests should produce the clean prediction."""
    ids, dropped, late, labels = rows.T
    np.testing.assert_array_equal(ids, np.arange(len(reference)))
    if (not np.isfinite(rows).all() or np.any(rows != np.floor(rows)) or
            np.any(dropped < 0) or np.any(late < 0) or np.any(dropped + late > 4)):
        raise ValueError("Invalid replay counts or labels")
    expected = np.where(dropped + late == 0, reference, 0)
    np.testing.assert_array_equal(labels, expected)
    return labels.astype(np.int8)


def evaluate(
    probe: Path, windows: np.ndarray, y: np.ndarray, subjects: np.ndarray
) -> dict[tuple[float, int, int], np.ndarray]:
    X = extract_features(windows)
    folds = list(participant_folds(X, y, subjects))
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(y)))
    # -1 marks an unprocessed row. A zero is an explicit abstention from C++.
    results = {case: np.full((TRIALS, len(y)), -1, dtype=np.int8) for case in CASES}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.txt"
        for fold, (train, valid) in enumerate(folds):
            print(f"Fold {fold + 1}/{len(folds)} | replaying {len(valid)} held-out windows", flush=True)
            model = build_model().fit(X[train], y[train])
            export_model(model, path)
            reference = model.predict(X[valid])
            inputs = windows[valid]
            for trial in range(TRIALS):
                # Pair scenarios without repeating a stream for another fold.
                stream = trial * len(folds) + fold
                for case in CASES:
                    args = [str(value) for value in (*case, SEED, stream)]
                    rows = run_probe(probe, inputs, path, *args, columns=4)
                    results[case][trial, valid] = check_rows(rows, reference)

    if np.any(results[CLEAN] <= 0) or np.any(results[OUTAGE] != 0):
        raise ValueError("Clean replay or total loss failed")
    np.testing.assert_array_equal(results[SHUFFLED], results[LOSS])
    np.testing.assert_array_equal(results[EXTENDED], results[LOSS])
    returned = results[DELAYED] != 0
    np.testing.assert_array_equal(results[DELAYED][returned], results[LOSS][returned])
    return results


def metrics(y: np.ndarray, predictions: np.ndarray) -> tuple[float | None, float, float]:
    """Pool requests across trials. Each row repeats the same held-out windows."""
    if (predictions.ndim != 2 or predictions.shape[1:] != y.shape or
            predictions.size == 0 or np.any(predictions < 0)):
        raise ValueError("Expected one prediction or abstention per requested window")
    returned = np.count_nonzero(predictions)
    correct = np.count_nonzero(predictions == y)
    accuracy = correct / returned if returned else None
    return accuracy, returned / predictions.size, correct / predictions.size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="Path to the CMake replay_probe executable")
    args = parser.parse_args()
    with open_dataset() as dataset:
        windows, y, subjects = load_split(dataset, "train")
    results = evaluate(args.probe, windows, y, subjects)
    print(f"{len(y)} training windows × {TRIALS} network trials | seed {SEED} | "
          f"{len(y) * TRIALS} requests per scenario")
    print(" Loss  Max ms  Deadline ms  Returned  Correct  Accuracy  Coverage  Correct/request  Range by trial")
    for (loss, delay, deadline), labels in results.items():
        accuracy, coverage, per_request = metrics(y, labels)
        score = f"{accuracy:.2%}" if accuracy is not None else "n/a"
        rates = np.mean(labels == y, axis=1)
        print(f"{loss:5.0%} {delay:7} {deadline:12} {np.count_nonzero(labels):9} "
              f"{np.count_nonzero(labels == y):8} {score:>9} {coverage:9.2%} {per_request:16.2%}  "
              f"{rates.min():.2%}–{rates.max():.2%}")
    print("All returned C++ labels matched the corresponding scikit-learn predictions.")


if __name__ == "__main__":
    main()
