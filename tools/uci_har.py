"""Fetch the pinned UCI HAR archive and check the official sensor splits."""
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
CACHE = Path(__file__).resolve().parents[1] / "data" / "uci-har.zip"
ROWS = {"train": 7352, "test": 2947}
SAMPLES_PER_WINDOW = 128
# UCI activity IDs start at 1.
ACTIVITIES = ("Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying down")
# Total acceleration preserves gravity, a useful reference for posture.
CHANNELS = ("total_acc_x", "total_acc_y", "total_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z")


def open_dataset() -> ZipFile:
    cached = CACHE.exists()
    if cached:
        raw = CACHE.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read(100_000_000)
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected UCI HAR archive checksum. Verify the source.")
    if not cached:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("xb") as target:
            target.write(raw)
    with ZipFile(BytesIO(raw)) as outer:
        return ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip")))


def load_split(dataset: ZipFile, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return signals in (window, sample, channel) order, labels and subject IDs."""
    rows = ROWS[split]

    def read(name: str, columns: int, dtype: type) -> np.ndarray:
        path = f"UCI HAR Dataset/{split}/{name}_{split}.txt"
        with dataset.open(path) as source:
            values = np.loadtxt(source, dtype=dtype, ndmin=2)
        if values.shape != (rows, columns) or not np.isfinite(values).all():
            raise ValueError(f"{path}: expected {rows} x {columns} finite values")
        return values

    labels = read("y", 1, int)[:, 0]
    subjects = read("subject", 1, int)[:, 0]
    if set(labels) != set(range(1, 7)):
        raise ValueError(f"{split}: expected activity IDs 1 through 6")
    signals = np.empty((rows, SAMPLES_PER_WINDOW, len(CHANNELS)), dtype=np.float32)
    for index, channel in enumerate(CHANNELS):
        signals[:, :, index] = read(f"Inertial Signals/{channel}", SAMPLES_PER_WINDOW, np.float32)
    return signals, labels, subjects


def main() -> None:
    seen = set()
    with open_dataset() as dataset:
        for split in ROWS:
            signals, labels, subjects = load_split(dataset, split)
            group = set(subjects)
            if seen.intersection(group):
                raise ValueError("Participants overlap across splits")
            seen.update(group)
            print(f"{split}: {signals.shape}, {len(group)} participants, {len(set(labels))} activities")
    if seen != set(range(1, 31)):
        raise ValueError("Expected participant IDs 1 through 30")
    print("Validated both splits with no shared participants.")


if __name__ == "__main__":
    main()
