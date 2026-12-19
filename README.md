# Stride — Real-Time Human Activity Recognition

Stride investigates how packet loss and limited compute affect activity
recognition from smartphone motion sensors. The first milestone validates
10,299 labeled windows from [UCI HAR](https://doi.org/10.24432/C54S4K)
across 21 training and 9 test participants, with no participant overlap.

![Acceleration and angular velocity for six activities](docs/signals.png)

Each row shows the middle 2.56-second window for one activity from training
participant 1. In these examples, sitting and standing both show little rotation.
When lying down, the dominant acceleration shifts from the X axis to Z.
Figure derived from Reyes-Ortiz et al. (2013), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Reproduce on macOS

The validator downloads the archive into `data/` and checks its SHA-256 digest.

```sh
python3.15 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python tools/uci_har.py
.venv/bin/python tools/plot_signals.py
```

Next, a Python logistic regression baseline will use participant-grouped
validation. Planned work includes C++20 inference, UDP replay under packet
loss and live iPhone input through Swift and Core Motion.
