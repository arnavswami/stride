"""Compute per-window features. Run with python -m tools.features."""
import numpy as np

from tools.uci_har import CHANNELS, SAMPLES_PER_WINDOW, load_split, open_dataset

FEATURE_NAMES = tuple(
    f"{channel}_{stat}"
    for stat in ("mean", "std", "min", "max")
    for channel in CHANNELS
)


def extract_features(windows: np.ndarray) -> np.ndarray:
    """Convert (windows, samples, channels) to one row per window in FEATURE_NAMES order."""
    expected = (SAMPLES_PER_WINDOW, len(CHANNELS))
    if windows.ndim != 3 or windows.shape[1:] != expected:
        raise ValueError(f"Expected (N, {expected[0]}, {expected[1]}), got {windows.shape}")
    if not np.isfinite(windows).all():
        raise ValueError("All sensor readings must be finite")

    # Reduce time only. Accumulate in float64 even for float32 sensor readings.
    means = windows.mean(axis=1, dtype=np.float64)
    stds = windows.std(axis=1, ddof=0, dtype=np.float64)
    minima = windows.min(axis=1)
    maxima = windows.max(axis=1)
    return np.concatenate((means, stds, minima, maxima), axis=1)


def main() -> None:
    with open_dataset() as dataset:
        windows, labels, _ = load_split(dataset, "train")
    features = extract_features(windows)
    print(f"Training windows {windows.shape} -> features {features.shape}")
    print("First window, grouped by sensor channel")
    print(f"{'Channel':<16} {'mean':>9} {'std':>9} {'min':>9} {'max':>9}")
    for index, channel in enumerate(CHANNELS):
        values = features[0, index::len(CHANNELS)]
        print(f"{channel:<16}", " ".join(f"{value:9.4f}" for value in values))

    # Labels are used only to interpret the features after extraction.
    column = FEATURE_NAMES.index("total_acc_x_std")
    for label, activity in ((1, "Walking"), (5, "Standing")):
        typical = np.median(features[labels == label, column])
        print(f"{activity}: median within-window X acceleration std = {typical:.4f} g")


if __name__ == "__main__":
    main()
