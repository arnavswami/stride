"""Compare native inference against scikit-learn on participant-held-out windows."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import f1_score

from tools.baseline import build_model, participant_folds
from tools.check_native import run_probe
from tools.export_model import export_model
from tools.features import extract_features
from tools.uci_har import ACTIVITIES, load_split, open_dataset


def check_values(actual: np.ndarray, expected: np.ndarray) -> float:
    """Fail on numerical drift and return the largest absolute difference."""
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False)
    return float(np.max(np.abs(actual - expected)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="Path to the CMake feature_probe executable")
    args = parser.parse_args()
    with open_dataset() as dataset:
        windows, y, subjects = load_split(dataset, "train")
    X = extract_features(windows)
    n = len(ACTIVITIES)
    predictions = np.zeros_like(y)  # Zero is outside the UCI activity IDs 1–6.
    max_score_error = max_probability_error = 0.0

    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.txt"
        for fold, (train, valid) in enumerate(participant_folds(X, y, subjects), start=1):
            model = build_model().fit(X[train], y[train])
            export_model(model, path)
            # The C++ process receives raw windows and fitted parameters only.
            rows = run_probe(args.probe, windows[valid], path, "--predict", columns=2 * n + 1)
            scores, probabilities, labels = rows[:, :n], rows[:, n:2 * n], rows[:, -1]
            held_out = X[valid]
            score_error = check_values(scores, model.decision_function(held_out))
            probability_error = check_values(probabilities, model.predict_proba(held_out))
            np.testing.assert_array_equal(labels, model.predict(held_out))
            predictions[valid] = labels
            max_score_error = max(max_score_error, score_error)
            max_probability_error = max(max_probability_error, probability_error)

            if fold == 1:
                print("First held-out window, native C++")
                for name, score, p in zip(ACTIVITIES, scores[0], probabilities[0], strict=True):
                    print(f"  {name:<12} score {score:8.3f}  probability {p:7.2%}")
                print(f"Predicted {ACTIVITIES[predictions[valid[0]] - 1]} | "
                      f"actual {ACTIVITIES[y[valid[0]] - 1]}")
            print(f"Fold {fold}: {len(valid)} labels matched | "
                  f"accuracy {np.mean(labels == y[valid]):.2%}")

    returned = np.count_nonzero(predictions)
    if returned != len(y):
        raise ValueError("Missing held-out predictions")
    correct = np.count_nonzero(predictions == y)
    print(f"Maximum absolute error: scores {max_score_error:.3g}, "
          f"probabilities {max_probability_error:.3g}")
    print(f"Agreement with Python: {returned}/{len(y)}")
    print(f"Correct: {correct}/{returned} | accuracy {correct / returned:.2%} | "
          f"macro-F1 {f1_score(y, predictions, average='macro'):.4f}")
    print(f"Coverage {returned / len(y):.2%} | correct per request {correct / len(y):.2%}")


if __name__ == "__main__":
    main()
