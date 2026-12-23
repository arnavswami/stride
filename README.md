# Stride — Real-Time Human Activity Recognition

Stride studies activity recognition under packet loss and limited compute.
[UCI HAR](https://doi.org/10.24432/C54S4K) provides 10,299 windows from 21 training and 9 separate test participants.

![Acceleration and angular velocity for six activities](docs/signals.png)

Each row shows training participant 1's middle 2.56-second window for one activity.
The dominant acceleration shifts from X while standing to Z while lying down.
Figure derived from Reyes-Ortiz et al. (2013), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Reproduce on macOS

Logistic regression reached 85.72% accuracy and 0.8516 macro-F1 in five participant folds.
[C++20 inference](docs/engineering.md#m33--native-inference) matched all 7,352 scikit-learn predictions.
[CPU benchmarks](docs/engineering.md#m52--cpu-benchmarks) compare Python, C++ and [offline replay](docs/engineering.md#m51--inference-under-packet-loss) through the [UDP reassembler](docs/engineering.md#m43--window-reassembly).

```sh
python3.15 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python tools/uci_har.py
.venv/bin/python tools/plot_signals.py
.venv/bin/python -m tools.features
.venv/bin/python -m tools.baseline
.venv/bin/python -m tools.evaluate
.venv/bin/python -m tools.mlp
.venv/bin/python -m unittest discover -s tests
```

The optional [PyTorch device check](docs/engineering.md#verify-the-host-and-cuda)
produced identical loss and gradients on Apple M2 CPU, MPS and RTX 4090 CUDA
for a three-element input.
