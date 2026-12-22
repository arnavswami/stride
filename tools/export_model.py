"""Export the first participant fold and optionally check native standardization."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline

from tools.baseline import fit_first_fold
from tools.check_native import run_probe
from tools.features import FEATURE_NAMES, extract_features
from tools.uci_har import ACTIVITIES, load_split, open_dataset

OUTPUT = Path(__file__).resolve().parents[1] / "artifacts" / "fold1.txt"


def export_model(model: Pipeline, path: Path) -> None:
    scaler = model.named_steps["scale"]
    classifier = model.named_steps["classifier"]
    n = len(FEATURE_NAMES)
    k = len(ACTIVITIES)
    if not np.array_equal(classifier.classes_, np.arange(1, k + 1)):
        raise ValueError("Expected one classifier row per UCI activity in ID order")
    if (scaler.mean_.shape != (n,) or scaler.scale_.shape != (n,)
            or classifier.coef_.shape != (k, n) or classifier.intercept_.shape != (k,)):
        raise ValueError("Unexpected model dimensions")
    arrays = (scaler.mean_, scaler.scale_, classifier.coef_, classifier.intercept_)
    if not all(np.isfinite(a).all() for a in arrays) or np.any(scaler.scale_ <= 0):
        raise ValueError("Expected finite parameters and positive scales")

    # 17 significant digits preserve a float64 through a decimal round trip.
    lines = ["stride-logreg-v1"]
    for name, mean, scale in zip(FEATURE_NAMES, scaler.mean_, scaler.scale_, strict=True):
        lines.append(f"{name} {mean:.17g} {scale:.17g}")
    for label, bias, weights in zip(
        classifier.classes_, classifier.intercept_, classifier.coef_, strict=True
    ):
        row = " ".join(f"{weight:.17g}" for weight in weights)
        lines.append(f"{label} {bias:.17g} {row}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, help="Check the export with the C++ feature_probe")
    args = parser.parse_args()
    with open_dataset() as dataset:
        windows, y, subjects = load_split(dataset, "train")
    X = extract_features(windows)
    model, train, valid = fit_first_fold(X, y, subjects)
    export_model(model, OUTPUT)
    print(f"Exported {OUTPUT.parent.name}/{OUTPUT.name} from {len(train)} fitting windows")
    if args.probe is None:
        return

    scaler = model.named_steps["scale"]
    expected = scaler.transform(X[valid])
    actual = run_probe(args.probe, windows[valid], OUTPUT)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False)
    j = FEATURE_NAMES.index("total_acc_x_std")
    print(f"{FEATURE_NAMES[j]}: ({X[valid[0], j]:.6f} - {scaler.mean_[j]:.6f})"
          f" / {scaler.scale_[j]:.6f} = {actual[0, j]:.4f}")
    print(f"Matched {len(valid)} validation windows × {len(FEATURE_NAMES)} standardized features")
    print(f"Maximum absolute difference: {np.max(np.abs(actual - expected)):.3g}")


if __name__ == "__main__":
    main()
