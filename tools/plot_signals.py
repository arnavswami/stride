"""Render one training window per activity for the same UCI HAR participant."""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from uci_har import load_split, open_dataset

ACTIVITIES = ("Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying down")
OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "signals.png"


def examples() -> np.ndarray:
    with open_dataset() as dataset:
        signals, labels, subjects = load_split(dataset, "train")

    # Use the middle recorded window for each activity, without ranking by motion.
    indices = []
    for label, activity in enumerate(ACTIVITIES, start=1):
        matches = np.flatnonzero((subjects == 1) & (labels == label))
        if not matches.size:
            raise ValueError(f"Missing training example for {activity}")
        indices.append(matches[len(matches) // 2])
    return signals[indices]


def plot(windows: np.ndarray) -> Figure:
    time = np.arange(windows.shape[1]) / 50
    fig = Figure(figsize=(11, 8))
    axes = fig.subplots(len(ACTIVITIES), 2, sharex=True, sharey="col")
    fig.subplots_adjust(left=.18, right=.97, top=.84, bottom=.10, wspace=.16, hspace=.28)
    ink = "#182d44"
    fig.text(.035, .934, "Six activities, one participant", size=21, weight="bold", color=ink)
    fig.text(.035, .895, "UCI HAR   /   Training participant 01   /   128 samples at 50 Hz", color="#526579")
    for col, title in enumerate(("Total acceleration (g)", "Angular velocity (rad/s)")):
        axes[0, col].set_title(title, color=ink, weight="bold", pad=10)
    for row, (activity, window) in enumerate(zip(ACTIVITIES, windows, strict=True)):
        axes[row, 0].text(-.13, .5, activity, transform=axes[row, 0].transAxes,
                          ha="right", va="center", color=ink, weight="bold")
        for col, ax in enumerate(axes[row]):
            for axis, color in enumerate(("#006D77", "#D55427", "#6450B2")):
                ax.plot(time, window[:, col * 3 + axis], color=color, lw=1.35,
                        label="XYZ"[axis])
            ax.set(xlim=(0, 2.56), xticks=np.arange(0, 2.6, .5), facecolor="#f5f8fa")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors="#526579", labelsize=9)
            ax.grid(color="#dae3ea", lw=.6)
            ax.set_axisbelow(True)
    fig.legend(handles=axes[0, 0].lines, loc="upper right", bbox_to_anchor=(.98, .97),
               frameon=False, ncols=3, handlelength=1.5)
    fig.text(.575, .035, "Elapsed time (seconds)", ha="center", color=ink)
    return fig


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    plot(examples()).savefig(OUTPUT, dpi=150)
