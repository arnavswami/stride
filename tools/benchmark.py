"""Measure single-window CPU inference on the first participant-held-out fold."""
import argparse
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from scipy.special import softmax
from sklearn.pipeline import Pipeline

from tools.baseline import fit_first_fold
from tools.export_model import export_model
from tools.features import extract_features
from tools.uci_har import load_split, open_dataset

TRIALS = 6  # Each of the three paths runs first twice.


def check_predictions(actual: np.ndarray, expected: np.ndarray) -> None:
    if actual.shape != expected.shape:
        raise ValueError("Expected one label and six probabilities for every held-out window")
    np.testing.assert_array_equal(actual[:, 0], expected[:, 0])
    np.testing.assert_allclose(actual[:, 1:], expected[:, 1:], rtol=0, atol=1e-12, equal_nan=False)


def python_trial(model: Pipeline, windows: np.ndarray, expected: np.ndarray) -> tuple[np.ndarray, int]:
    inputs = [windows[i:i + 1] for i in range(len(windows))]
    classes = model.classes_

    def predict_one(window):
        # Get the scores once. Calling both predict and predict_proba would repeat inference.
        scores = model.decision_function(extract_features(window))[0]
        return classes[scores.argmax()], softmax(scores)

    def verify(results):
        labels, probabilities = zip(*results, strict=True)
        check_predictions(np.column_stack((labels, probabilities)), expected)

    verify([predict_one(window) for window in inputs])
    latency = np.empty(len(inputs), dtype=np.int64)
    results = [None] * len(inputs)
    for i, window in enumerate(inputs):
        start = perf_counter_ns()
        results[i] = predict_one(window)
        latency[i] = perf_counter_ns() - start
    verify(results)

    outputs = [None] * len(inputs)
    start = perf_counter_ns()
    for i, window in enumerate(inputs):
        outputs[i] = predict_one(window)
    pass_ns = perf_counter_ns() - start
    verify(outputs)
    return latency, pass_ns


def native_trial(
    executable: Path, path: Path, payload: bytes, expected: np.ndarray, *, replay: bool
) -> tuple[np.ndarray, int]:
    command = [str(executable), str(path)]
    if replay:
        command.append("--replay")
    output = subprocess.check_output(command, input=payload)
    # The native clock excludes starting the process, model loading and both pipes.
    elapsed, _, rows = output.partition(b"\n")
    samples = np.loadtxt(BytesIO(rows), ndmin=2)
    check_predictions(samples[:, 1:], expected)
    return samples[:, 0], int(elapsed)


def summarize(trials: list[tuple[np.ndarray, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool latency samples, but compute throughput from separately timed full passes."""
    latency = np.stack([samples for samples, _ in trials])
    elapsed = np.array([duration for _, duration in trials])
    if (latency.ndim != 2 or latency.size == 0 or not np.isfinite(latency).all()
            or np.any(latency < 0) or not np.isfinite(elapsed).all() or np.any(elapsed <= 0)):
        raise ValueError("Invalid benchmark timings")
    percentiles = np.percentile(latency, [50, 95, 99]) / 1_000
    medians = np.median(latency, axis=1) / 1_000
    rates = latency.shape[1] * 1_000_000_000 / elapsed
    return percentiles, medians, rates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="Path to the Release stride_benchmark executable")
    args = parser.parse_args()
    with open_dataset() as dataset:
        windows, y, subjects = load_split(dataset, "train")
    features = extract_features(windows)
    model, _, valid = fit_first_fold(features, y, subjects)
    inputs = np.ascontiguousarray(windows[valid], dtype=np.float32)
    payload = inputs.tobytes()
    reference = np.column_stack((model.predict(features[valid]), model.predict_proba(features[valid])))
    paths = ("Python", "C++", "C++ replay")
    results = {name: [] for name in paths}
    print(f"CPU | held-out participants {np.unique(subjects[valid])} | {len(valid)} windows | "
          f"batch 1 | {TRIALS} trials", flush=True)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.txt"
        export_model(model, path)
        print(f"Exported model {path.stat().st_size:,} bytes | C++ replay includes inference, "
              "excludes sockets and waiting", flush=True)
        for trial in range(TRIALS):
            # Rotate which implementation runs first as CPU load and temperature change.
            offset = trial % len(paths)
            for name in paths[offset:] + paths[:offset]:
                if name == "Python":
                    sample = python_trial(model, inputs, reference)
                else:
                    sample = native_trial(args.executable, path, payload, reference,
                                          replay=name == "C++ replay")
                results[name].append(sample)

    correct = np.count_nonzero(reference[:, 0] == y[valid])
    print(f"All paths matched Python labels and probabilities | {correct}/{len(valid)} correct | "
          f"accuracy {correct/len(valid):.2%} | coverage 100% | correct/request {correct/len(valid):.2%}")
    print("Latency in microseconds                            Serial windows/s")
    print("Path             p50      p95      p99     p50 range       Median (range)")
    for name, trials in results.items():
        (p50, p95, p99), medians, rates = summarize(trials)
        print(f"{name:12} {p50:7.2f}  {p95:7.2f}  {p99:7.2f}  {medians.min():6.2f}–{medians.max():6.2f}"
              f"  {np.median(rates):9,.0f} ({rates.min():,.0f}–{rates.max():,.0f})")


if __name__ == "__main__":
    main()
