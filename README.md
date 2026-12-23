# Stride — Human activity recognition from smartphone sensors

Stride uses recorded smartphone accelerometer and gyroscope data to recognize
walking, going upstairs or downstairs, sitting, standing and lying down.
It measures how well a classifier generalizes to new people and how often
it returns a correct prediction when packets go missing.

## Activity recognition

Each [UCI HAR](https://doi.org/10.24432/C54S4K) window contains 128 samples
per channel at 50 Hz (2.56 seconds). In [five-fold cross-validation](docs/engineering.md#m23--participant-grouped-validation),
all windows from each of the 21 training participants stay together.
For each split, we fit the scaler and model on four folds and evaluate on the
fifth. The official test set (2,947 windows from nine more people) remains reserved.

| Model on CPU | Input per window | Correct / 7,352 | Validation accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: |
| [Logistic regression](tools/baseline.py) | 24 statistics | 6,302 | 85.72% | 0.8516 |
| [PyTorch MLP](tools/mlp.py) | 24 statistics | 6,289 | 85.54% | 0.8492 |
| [PyTorch 1D CNN](tools/cnn.py) | 128 × 6 ordered readings | **6,489** | **88.26%** | **0.8845** |

All three models returned a prediction for every window (100% coverage).
Logistic regression and the multilayer perceptron (MLP) use the mean, standard
deviation, minimum and maximum of each of the six channels. The convolutional
neural network (CNN) learns short motion patterns directly from the sequence.

The CNN classified **200 more windows correctly** than the MLP (+2.72 percentage points).
It confused walking with going upstairs **299 fewer times** (386 → 87) and
sitting with standing **178 more times** (355 → 533), counting both directions.
It scored lower on two of the five folds. The [experiment log](docs/engineering.md#m62--local-neural-models)
includes the architecture, per-fold scores and Apple GPU results.

## C++20 inference and UDP

The [C++ classifier](native/model.cpp) runs the logistic regression baseline.
Python fits and exports the scaler and weights. C++ computes the same features,
standardizes them and returns an activity and six probabilities.

- **Agreement.** C++ matched [all 7,352 scikit-learn predictions](docs/engineering.md#m33--native-inference).
  Both implementations got 6,302 right.
- **Latency.** On an Apple M2, median time per window was **238.62 µs in Python**
  and **2.54 µs in C++**. The [benchmark](docs/engineering.md#m52--cpu-benchmarks)
  timed 1,420 windows over six trials after warmup, one window per call.
  It includes feature extraction through prediction and excludes network time.
- **Packet handling.** The [UDP receiver](native/udp_demo.cpp) reassembles four
  packets in a fixed-size buffer, accepts any arrival order, ignores identical
  duplicates and discards incomplete windows after 250 ms. All
  [347,616 offline cases](docs/engineering.md#m43--window-reassembly) recovered
  the original bytes across 24 arrival orders for each of 7,352 UCI training
  windows and 7,132 external pilot windows.

### What packet loss costs

[Offline replay](docs/engineering.md#m51--inference-under-packet-loss) feeds only
complete windows into the C++ classifier. Each scenario below used 36,760
requests, independent packet drops and no added delay. The deadline applies
to replay of recorded windows.

| Packet loss | Accuracy on returned predictions | Coverage | Correct per request |
| ---: | ---: | ---: | ---: |
| 0% | 85.72% | 100% | 85.72% |
| 10% | 85.81% | 65.77% | **56.44%** |

With 10% loss, 24,178 requests produced a prediction and 20,748 were correct.
Accuracy on the surviving windows alone hides the cost of missing packets.

## Reproduce on macOS

From the repository root, install the pinned dependencies. The first model run
downloads the [checksum-verified archive](tools/uci_har.py) into `data/`.

```sh
python3.15 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m tools.evaluate
.venv/bin/python -m tools.mlp --device cpu
.venv/bin/python -m tools.cnn --device cpu
```

Both neural models use 30 epochs per fold, batch size 64, Adam at 0.001
and seed 42. Add `--epochs 1` for a quick check. Choose `--device mps` on Apple
Silicon or `--device cuda` on a CUDA machine. These commands run locally.
The [CUDA check](docs/engineering.md#verify-the-host-and-cuda) verified a forward
and backward pass on an RTX 4090. Full training was evaluated on CPU and MPS.

For the native checks, use CMake 3.20 or newer and the Xcode Command Line Tools.
The [reference build](docs/engineering.md#m31--native-window-statistics) selects
the macOS SDK headers explicitly because Apple Clang could not locate `<array>`
with its default search path on the development Mac.

```sh
sdk="$(xcrun --sdk macosx --show-sdk-path)"
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python" \
  -DCMAKE_CXX_FLAGS="-nostdinc++ -isystem $sdk/usr/include/c++/v1"
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure
.venv/bin/python -m tools.check_inference build/release/feature_probe
.venv/bin/python -m tools.evaluate_replay build/release/replay_probe
.venv/bin/python -m tools.benchmark build/release/stride_benchmark
```

The native tests include UDP on localhost. Both Release and Debug with
AddressSanitizer and UndefinedBehaviorSanitizer passed all eight CTest checks.

## Sensor examples

![Acceleration and angular velocity for six activities](docs/signals.png)

Each row shows training participant 1's middle 2.56-second window for one activity.
The dominant acceleration shifts from X while standing to Z while lying down.
Figure derived from Reyes-Ortiz et al. (2013), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
