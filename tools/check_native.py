"""Compare C++ feature extraction with NumPy on the official training split."""
import argparse
import subprocess
from pathlib import Path

import numpy as np

from tools.features import FEATURE_NAMES, extract_features
from tools.uci_har import load_split, open_dataset


def run_probe(
    probe: Path, windows: np.ndarray, *args: Path | str, columns: int = len(FEATURE_NAMES)
) -> np.ndarray:
    """Stream float32 windows to the local test executable and read one row per window."""
    result = subprocess.run(
        [probe, *args], input=np.asarray(windows, dtype=np.float32).tobytes(),
        stdout=subprocess.PIPE, check=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float64).reshape(len(windows), columns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="Path to the CMake feature_probe executable")
    args = parser.parse_args()

    with open_dataset() as dataset:
        windows, _, _ = load_split(dataset, "train")
    windows = np.asarray(windows, dtype=np.float32)
    expected = extract_features(windows)
    actual = run_probe(args.probe, windows)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False)
    print(f"Matched {expected.shape[0]} windows × {expected.shape[1]} features")
    print(f"Maximum absolute difference: {np.max(np.abs(actual - expected)):.3g}")


if __name__ == "__main__":
    main()
