# Stride — Real-Time Human Activity Recognition

Stride investigates how packet loss and limited compute affect activity
recognition. [UCI HAR](https://doi.org/10.24432/C54S4K) provides 10,299 smartphone
sensor windows from 21 training and 9 test participants, with no overlap in participants.

![Acceleration and angular velocity for six activities](docs/signals.png)

Each row shows the middle 2.56-second window for one activity from training
participant 1. In these examples, sitting and standing both show little rotation.
When lying down, the dominant acceleration shifts from the X axis to Z.
Figure derived from Reyes-Ortiz et al. (2013), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Reproduce on macOS

The 24-feature CPU baseline achieved 85.72% pooled accuracy and 0.8516 macro-F1
in five-fold validation grouped by participant. See the [engineering log](docs/engineering.md).

```sh
python3.15 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python tools/uci_har.py
.venv/bin/python tools/plot_signals.py
.venv/bin/python -m tools.features
.venv/bin/python -m tools.baseline
.venv/bin/python -m tools.evaluate
.venv/bin/python -m unittest discover -s tests
```
