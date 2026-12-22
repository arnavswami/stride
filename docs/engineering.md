# Stride engineering log

## System design

The Python baseline turns one complete 2.56-second sensor window into six
activity probabilities. The inference path needs only the readings and fitted
parameters. Participant IDs control the split. Labels supervise training and
score predictions. Neither belongs in the feature vector.

| Stage | Input | Output per window |
| --- | --- | --- |
| [Sensor loading](../tools/uci_har.py) | UCI HAR at 50 Hz | 128 samples × 6 channels |
| [Feature extraction](../tools/features.py) | One complete window | 24 statistics in `FEATURE_NAMES` order |
| [Standardization](../tools/baseline.py) | Statistics and fitted scale parameters | 24 unitless values |
| [Classification](../tools/baseline.py) | Standardized values and fitted weights | Six probabilities in `classes_` order |

Python fits and exports the model. [C++20 inference](../native/model.cpp)
accepts a complete window and a loaded model, then returns six scores, six
probabilities and a UCI activity ID. This function has no Python, file or
network dependency. The current evaluation uses recorded windows.

## M1 · Data and split

[UCI HAR](https://doi.org/10.24432/C54S4K) has 7,352 training windows from
21 participants and 2,947 test windows from nine others. The loader pins
the archive checksum and validates finite signals and participant separation.
Adjacent windows overlap by 50%, so splitting individual windows risks sharing
sensor samples between fitting and validation. Reserve the official test set
for final evaluation.

## M2.1 · Window statistics

Keep total acceleration XYZ, including gravity for posture, then gyroscope XYZ.
Compute the mean, population standard deviation, minimum and maximum in four
blocks of six columns. These operations use only the current window. They
discard time order, so reversing the samples leaves the statistics unchanged
apart from rounding.

Across training windows, the median X acceleration standard deviation was
0.2195 g for walking and 0.0031 g for standing. This motivates using variation
as a feature. It does not measure classification accuracy.

## M2.2 · First CPU fit

Run `.venv/bin/python -m tools.baseline` from the project root with the
[pinned dependencies](../requirements.txt). The reference environment uses
Python 3.15.3 on Apple Silicon. The command reads only the official training split.

| First split of five, `GroupKFold` without shuffling | Windows | Participants |
| --- | ---: | --- |
| Fit | 5,932 | 17 remaining training participants |
| Validate | 1,420 | IDs 14, 15, 19, 25 |

The split and L-BFGS solver are deterministic and use no random seed.
Fit the scaler and classifier together on the fitting rows. For feature
$j$, use $z_j=(x_j-\mu_j)/\sigma_j$ with fitting-set statistics. A constant
column uses a divisor of one. Scaling keeps sensor units from determining
the relative cost of the L2 weight penalty.

Each activity gets a score $s_k=w_k^T z+b_k$ and probability
$p_k=\exp(s_k)/\sum_r\exp(s_r)$. Training minimizes the sum of negative
log probabilities of the true labels plus $\frac{1}{2}\lVert W\rVert_F^2$
with `alpha=1`. The solver has a 1,000-iteration limit.

The [baseline tests](../tests/test_baseline.py) check split isolation,
constant features, validation outliers and agreement with NumPy softmax.

The first CPU run and a repeat both classified **1,146 of 1,420** validation
windows correctly (274 errors). Coverage was 100%, so accuracy on returned
predictions and correct predictions per request were both 80.70%. Always
predicting the most frequent fitting class (lying down) would score 279 of
1,420 (19.65%). These figures describe one validation split on complete
windows. The official test set remains reserved for final evaluation.

## M2.3 · Participant-grouped validation

Run `.venv/bin/python -m tools.evaluate` to reproduce the per-class report
and matrix. [Evaluation](../tools/evaluate.py) repeats the M2.2 pipeline
with a fresh scaler and classifier per fold. Every training window receives
one prediction from a model fitted on other participants.

| Fold | Held-out participant IDs | Windows | Accuracy | Macro-F1 | Most confused pair (errors both ways) |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | 14, 15, 19, 25 | 1,420 | 80.70% | 0.7878 | Walking / downstairs (104) |
| 2 | 6, 16, 21, 22 | 1,420 | 77.04% | 0.7523 | Sitting / standing (118) |
| 3 | 3, 11, 17, 26 | 1,417 | 94.78% | 0.9446 | Walking / upstairs (32) |
| 4 | 1, 7, 23, 30 | 1,410 | 91.21% | 0.9115 | Walking / upstairs (50) |
| 5 | 5, 8, 27, 28, 29 | 1,685 | 85.04% | 0.8476 | Sitting / standing (122) |

Pooling all 7,352 predictions gives **6,302 correct** and **1,050 errors**.
Coverage was 100% on complete windows, so both accuracy and correct predictions
per request were 85.72%. Macro-F1 was 0.8516, averaging the six class F1
scores equally after pooling. The change from 80.70% reflects broader validation
with the same model settings. The official test set remains untouched by evaluation.

![Pooled validation confusion matrix](confusion.png)

Walking and going upstairs accounted for 368 errors (180 + 188). Sitting and
standing accounted for 325 (159 + 166), including 39 in fold 1. Together these
two pairs explain 66% of errors. Preserve the same folds for model comparisons
because accuracy varied considerably across participant groups.

## M2.4 · One hidden layer on CPU

Run `.venv/bin/python -m tools.mlp` to test whether nonlinear combinations
of the same 24 features improve recognition. The [PyTorch model](../tools/mlp.py)
reuses the five participant splits and metrics above. It still has no access
to sample order within each window.

Each fold fits a new scaler on training rows and trains a fresh network.
For standardized input $x$, the hidden layer computes $h=\max(0,W_1x+b_1)$
elementwise. Its 32 activations feed six scores $s=W_2h+b_2$. The two layers
learn $32(24+1)+6(32+1)=998$ weights and biases. Cross-entropy takes raw
scores and zero-based targets. Inference uses softmax and maps the winning
index back to UCI IDs 1–6.

Initial settings are PyTorch 2.16.0, CPU float32, seed 42 reset per fold,
30 epochs, shuffled batches of up to 64 and Adam at a learning rate of 0.001.
The command reports mean training loss for the first and last epochs and
validation predictions from the final epoch. It keeps models in memory only.

The seed 42 run and repeat matched across all five folds. MLP validation
accuracy in fold order was 81.27%, 77.89%, 94.71%, 90.07% and 84.09%.
Both models returned a prediction for every complete window (100% coverage),
so accuracy equals correct predictions per request.

| Pooled validation | Logistic regression | MLP |
| --- | ---: | ---: |
| Correct out of 7,352 | 6,302 | 6,289 |
| Accuracy | 85.72% | 85.54% |
| Macro-F1 | 0.8516 | 0.8492 |
| Walking / upstairs errors | 368 | 386 |
| Sitting / standing errors | 325 | 355 |
| Walking / downstairs errors | 223 | 161 |

Comparing the same held-out windows, the MLP corrected 246 baseline errors
and missed 259 windows the baseline classified correctly. Both missed 804.
Retain logistic regression as the reference model. This single seed shows
no pooled improvement from the larger model. Repeating the same seed checks
reproducibility but does not measure sensitivity to initialization.

## M3.1 · Native window statistics

[C++20](../native/features.cpp) borrows a fixed-size [window](../native/features.hpp)
of 128 × 6 floats and returns 24 doubles in the same order as NumPy. The caller
must fill every sample. The array fixes the dimensions but cannot distinguish
a missing reading from a real zero. Reject nonfinite readings before inference.
Use a second pass over each channel to square deviations from its mean.
This avoids subtracting two nearly equal numbers for quiet signals.

Run from the repository root after the Python setup. On the reference Mac,
Apple Clang 21 found an incomplete set of standard headers by default. The
following flags select the installed SDK headers for this build only.

```sh
sdk="$(xcrun --sdk macosx --show-sdk-path)"
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-nostdinc++ -isystem $sdk/usr/include/c++/v1"
cmake --build build/release
ctest --test-dir build/release --output-on-failure
.venv/bin/python -m tools.check_native build/release/feature_probe
```

The [native test](../tests/features_test.cpp) checks all 24 positions on a
hand-computed example and rejects NaN and both infinities. The [comparison](../tools/check_native.py)
pipes identical float32 training inputs to a local test executable and checks
each result against NumPy with absolute tolerance `1e-12` and zero relative tolerance.
On Apple M2 with CMake 4.2.3 and Apple Clang 21.0.0, all 7,352 × 24 values
passed. Maximum absolute error was zero in Release and `2.22e-16` in Debug
with AddressSanitizer and UndefinedBehaviorSanitizer. The comparison uses
no labels, model fitting, random sampling or official test windows.

## M3.2 · Native standardization

The [exporter](../tools/export_model.py) fits the M2.2 pipeline on fold 1's
5,932 fitting windows. It writes `artifacts/fold1.txt` locally. This is a
validation model. Keep the generated file out of Git.

The first line identifies `stride-logreg-v1`. Each of the next 24 rows holds
a feature name, fitted mean and `scale_` in `FEATURE_NAMES` order. Six rows
follow in UCI activity ID order, each with an ID, intercept and 24 weights.
Text with 17 significant digits keeps the 198 parameters inspectable and
preserves float64 precision. The [C++ loader](../native/model.cpp) checks the
version, row order, dimensions, finite values and positive divisors once per
file. Only the scaler is used for this stage.

For each feature, compute $z_j=(x_j-\mu_j)/s_j$ with the exported divisor.
For a constant training feature, scikit-learn sets $s_j=1$. A zero divisor
indicates an invalid export. Never estimate scaling statistics on a new window.

After configuring CMake as in M3.1, run from the repository root.

```sh
cmake --build build/release
ctest --test-dir build/release --output-on-failure
.venv/bin/python -m tools.export_model --probe build/release/feature_probe
```

The probe reads the saved model and processes raw windows from participants
14, 15, 19 and 25. All 1,420 × 24 standardized values matched the Python
pipeline within absolute tolerance `1e-12` with zero relative tolerance.
On the M3.1 Mac with scikit-learn 1.10.0, maximum absolute error was zero
in Release and `1.33e-15` in Debug with both sanitizers. This verifies
extraction and scaling. The official test split stays reserved.

## M3.3 · Native inference

[Prediction](../native/model.hpp) starts with a 128 × 6 float window. For each
of six classes, accumulate the intercept and 24 weighted standardized features
in double precision. A row of weights is contiguous and the dimensions are
fixed, so a pair of loops suffices without a matrix library.

Select the first maximum score, matching scikit-learn. Add one to its index
to obtain the UCI ID. Selecting before softmax preserves distinctions that
rounding probabilities could erase. With $m=\max_k s_k$, compute
$p_k=\exp(s_k-m)/\sum_r\exp(s_r-m)$. The common factor cancels. At least one
exponential equals one and none exceeds one. [Native tests](../tests/model_test.cpp)
cover a hand-calculated result, extreme scores, ties, near ties and overflow.

After configuring CMake as in M3.1, run from the project root.

```sh
cmake --build build/release
ctest --test-dir build/release --output-on-failure
.venv/bin/python -m tools.check_inference build/release/feature_probe
```

The [comparison](../tools/check_inference.py) repeats the five M2.3 folds with
a fresh scaler and classifier per fold. It exports each fit to a temporary
file and sends raw held-out windows to the C++ process. Each window is scored
once. Python checks scores and probabilities with absolute tolerance `1e-12`
and zero relative tolerance, and requires identical predicted IDs.

On the M3.1 Mac, Release and Debug with AddressSanitizer and
UndefinedBehaviorSanitizer both produced these results.

| Check | Result |
| --- | ---: |
| Maximum absolute score difference | 1.42 × 10⁻¹⁴ |
| Maximum absolute probability difference | 2.05 × 10⁻¹⁵ |
| Activity IDs matching scikit-learn | 7,352 / 7,352 |
| Accuracy on returned predictions | 6,302 / 7,352 (85.72%) |
| Pooled macro-F1 | 0.8516 |
| Coverage on complete windows | 100% |
| Correct predictions per request | 85.72% |

Both implementations made the same 1,050 errors. This establishes a reference
for replay experiments. Inference latency, packet loss and live phone behavior
remain unmeasured. The official test split remains reserved for final evaluation.
