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

The [M6.2 PyTorch experiments](#m62--local-neural-models) use the same windows,
labels and participant splits. The MLP consumes the 24 statistics. The CNN
branches off after sensor loading to keep the samples in time order. Both
models run separately from the native classifier and UDP receiver.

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

## M4.1 · UDP on localhost

[udp_demo](../native/udp_demo.cpp) uses two processes and IPv4 UDP sockets
bound to `127.0.0.1`. Port zero asks the OS for an available local port.
The sender targets the receiver's assigned port. Each socket has one C++
owner that closes it on scope exit. No network settings or external services
are needed. Other local processes can send to the port while it is open.

The synthetic payload is 768 bytes, the size of 32 samples × 6 channels ×
4 bytes. Byte `i` equals `i % 251`. The receiver accepts one datagram and
checks its exact size and contents. One extra byte of buffer space detects
oversized input even if the OS truncates it. This check detects mismatches
but provides no authentication. Sensor encoding and inference remain separate.

After the M3.1 configuration, run from the repository root in terminal A.

```sh
cmake -S . -B build/release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/release
ctest --test-dir build/release --output-on-failure
build/release/udp_demo receive
```

In terminal B, run `build/release/udp_demo send PORT` from the same directory,
replacing `PORT` with the number after `127.0.0.1:` in terminal A. The receiver
exits after one datagram or a 60-second wait. To observe a timeout, run
`build/release/udp_demo receive 1000` without sending. The optional timeout
is in milliseconds and applies only to this one receive call.

On the M3.1 Mac, the [loopback tests](../tests/udp_loopback.py) passed in
Release and Debug with both sanitizers. They exercise two C++ processes,
verify the sender independently with Python, and cover invalid arguments,
empty, short, oversized or altered datagrams and a missing sender. This
checks local delivery only. Packet loss and reordering remain unmeasured.

## M4.2 · Sensor packets

Use [UCI HAR](https://doi.org/10.24432/C54S4K) for controlled replay. Keeping
the recordings fixed lets us change delivery conditions independently. For a
later placement study, [RealWorld](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/)
lists both sensors for all six activities across 15 participants. Check the
waist recordings for [source timing gaps](https://www.mdpi.com/2227-7080/14/12/801)
before introducing network loss.

### Stride packet format, version 1

The [encoder](../native/packet.cpp) borrows one complete window. Each of
four UDP datagrams carries 32 consecutive samples, preserving all six channels
at each instant. Packet index `i` starts at row `32 * i`. Splitting 3,072 bytes
of readings keeps each message small at the cost of four headers and four
opportunities for loss. Actual path limits vary ([RFC 8085 §3.2](https://www.rfc-editor.org/rfc/rfc8085#section-3.2)).

| Byte offset | Size | Meaning |
| --- | ---: | --- |
| 0–1 | 2 | ASCII `ST` identifies Stride |
| 2 | 1 | Version 1 |
| 3 | 1 | Packet index 0–3 |
| 4–7 | 4 | Unsigned 32-bit window ID, most significant byte first |
| 8–775 | 768 | 32 rows of acceleration XYZ in g including gravity, then gyroscope XYZ in rad/s per row |

Each reading is IEEE 754 binary32, most significant byte first. Encode fields
explicitly to avoid compiler padding and host byte order. The application
passes 776 bytes per send, 3,104 bytes per window, excluding UDP and IP
headers. No labels, participant IDs or model parameters travel with the data.

The [sender](../native/udp_demo.cpp) reads one native float32 window from
standard input and checks it before the first send. The decoder rejects
incorrect size, marker, version, index and nonfinite values. The `inspect`
command reports four individually decoded packets in arrival order with a
timeout per receive. It cannot establish that they form one complete window.
UDP can [reorder or duplicate messages](https://www.rfc-editor.org/rfc/rfc8085#section-3.3).
This unauthenticated experiment is limited to IPv4 loopback.

At 50 Hz each packet represents 640 ms of motion. This demo sends four
packets back to back from a recorded window. A 250 ms deadline from the
first packet would expire before a live sender could collect the second
block. Evaluate timing separately for live acquisition.

### Verification

After the M3.1 configuration, run from the repository root.

```sh
cmake --build build/release
ctest --test-dir build/release --output-on-failure
.venv/bin/python -m tools.check_packets build/release/udp_demo --window 0
```

The [Python receiver](../tools/check_packets.py) binds an OS-assigned
localhost port. It checks each header and compares each payload against
the corresponding NumPy slice in big-endian order. IDs 0 and 7,351, the
first and last training windows, both matched over UDP on the M3.1 Mac.
[Packet tests](../tests/packet_test.cpp) and [loopback tests](../tests/udp_loopback.py)
passed in Release and Debug with AddressSanitizer and UndefinedBehaviorSanitizer.
Cases include signed zero, reversed delivery, malformed input and an invalid
final reading that must prevent all sends.

A separate offline check used the Release library with each training row
index as the window ID. For each of 7,352 windows, decode all four packets
and compare every float's bits with the original. Independently compare each
encoded packet with Python `struct.pack("!2sBBI", b"ST", 1, i, window_id)`
followed by `window[32*i:32*(i+1)].astype(">f4").tobytes()`. All 29,408
packets and 5,646,336 readings matched. No network or classifier ran in this
check. M4.3 adds reassembly and a replay deadline.

### External sensor compatibility pilot

Keep UCI HAR fixed for network tests. To check data portability, reuse the
M2.2 fold-1 scaler and classifier without fitting, axis rotation or tuning.
The reference is 1,146/1,420 correct (80.70%) on the four held-out training
participants. The official test split remains reserved.

Each external pilot uses two people, 128 samples at 50 Hz and a 64-sample
step within each trial. Preserve native axes and convert units to g and rad/s.
Results are exploratory and window-weighted. Reserve other people for future
evaluation. Coverage here measures source eligibility before network replay.

| Source | Returned / candidates | Correct / returned | Correct / candidates |
| --- | ---: | ---: | ---: |
| [RealWorld](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/) waist, 1 and 2 | 3,034/5,613 | 70.24% | 37.97% |
| [AICOS-HAR](https://doi.org/10.5281/zenodo.19452049) right pocket S68, jacket S87 | 703/703 | 17.35% | 17.35% |
| [MotionSense](https://github.com/mmalekzadeh/motion-sense) front pocket, 1 and 2 | 1,709/1,709 | 14.75% | 14.75% |
| [USC-HAD](https://sipi.usc.edu/had/) hip IMU, 1 and 2 | 1,686/1,686 | 63.05% | 63.05% |

Align RealWorld by timestamps over the shared interval. Reject a window if
any sample requires interpolation across more than 100 ms. For AICOS, align
both streams at 200 Hz with the same gap limit. For MotionSense, sum gravity
and user acceleration and exclude jogging. Lying is absent but remains a
possible prediction. For USC-HAD v1, use all trials of activities 1, 4, 5,
8, 9 and 10, treating sleeping as a proxy for lying. Downsample AICOS and
100 Hz USC-HAD with SciPy `resample_poly` and line padding.

On the M3.1 build, NumPy and C++ agreed on all 7,132 predictions. All 28,528
packets passed an offline byte comparison. Separately, matching RealWorld
waist and thigh streams on a shared grid retained 1,493 of 5,612 intervals.
On those same intervals the model scored 73.41% at the waist and 32.42% at
the thigh. Evaluate placement separately before combining training sources.

The RealWorld waist result depends on the interpolation limit. At 60 ms
the classifier got 704/774 correct (90.96%), but retained 13.79% of 5,613
candidates, with 681 sitting or lying windows. At 200 ms it got 3,075/4,791
correct (64.18%) and retained 85.36%. Correct predictions per candidate
were 12.54% and 54.78% respectively. These gaps were present in the
recordings before packetization.

## M4.3 · Window reassembly

The [receiver](../native/udp_demo.cpp) expects one window ID per replay.
One [assembly](../native/reassembly.hpp) owns 128 × 6 float32 readings
(3,072 bytes) and four presence flags. Incoming IDs cannot allocate new
buffers. The first valid, matching packet selects a loopback source port
for the request. This limits accidental mixing and provides no authentication.

The [assembly logic](../native/reassembly.cpp) uses a fixed deadline from a
monotonic clock. The 250 ms replay budget starts immediately before announcing
the port, so zero arrivals also expire. Packets must reach the assembly
before the deadline. Processing time and local scheduling count toward it.
This budget only applies to replay of already collected samples.

| Event while pending | Action |
| --- | --- |
| Invalid packet, different ID or different selected peer | Ignore and keep the same deadline |
| First copy of index `i` | Copy 32 rows starting at `32 * i` and mark that index |
| Identical repeat | Count it once per repeat and leave the rows unchanged |
| Different bytes for a received index | Reject the request as conflicting |
| All four indices present | Make the complete window available to the caller |
| Deadline reached with any index absent | Report missing indices and discard the partial window |

Completion, expiry and conflict are final. No partial readings reach inference.
The demo reports the outcome without running a classifier. The Python check
captures the four verified datagrams and forwards them to the C++ receiver
in the specified order. From the project root after the M3.1 build setup, run

```sh
cmake --build build/release
ctest --test-dir build/release --output-on-failure
.venv/bin/python -m tools.check_packets build/release/udp_demo --window 42 --order 2 0 2 3 1
.venv/bin/python -m tools.check_packets build/release/udp_demo --window 42 --order 2 0 2 3
```

Window 42 completed with one duplicate in the first run. The second run
expired missing packet 1. An empty `--order` expired missing all four.
The checker treats an expected expiry as a passing test.

On the M3.1 Mac, Release and Debug with AddressSanitizer and
UndefinedBehaviorSanitizer passed all five CTest targets. The
[native tests](../tests/reassembly_test.cpp) use explicit times to check
all 15 incomplete subsets, conflicts, late packets and the deadline boundary.
[Loopback tests](../tests/udp_loopback.py) also exercise two sender ports.

For an offline check, pipe consecutive native float32 windows to
`build/release/reassembly_test --stdin`. Each window is encoded once and
decoded in all 24 orders, submitting each packet twice. The fourth unique
index closes the request, so its repeat is ignored. All 7,352 UCI training
windows and the 7,132 eligible external pilot windows matched byte for byte
in all 347,616 cases. This measures reconstruction correctness. It does
not estimate network reliability or classification accuracy.

## M4.4 · Packet loss simulation

How often can the receiver reconstruct all 128 samples before its deadline?
The [offline simulator](../native/simulation.cpp) passes four encoded packets
per request through a simulated network and feeds timely arrivals to the M4.3
reassembler. Each request uses the same synthetic window of distinct values.
Every completed window must match the input. Virtual time lets us test a
precise cutoff without opening sockets, sleeping or accessing participant data.

For each packet, independently drop it with probability `p` and draw an
integer delay uniformly from 0 through `D` ms. All four packets start at
the request time. A surviving packet must arrive strictly before 250 ms.
Of the `D + 1` possible delays, `min(250, D + 1)` qualify. Independence gives

```text
P(usable packet) = (1 - p) × min(250, D + 1) / (D + 1)
P(complete window) = P(usable packet)^4
Measured window coverage = complete windows / requested windows
```

From the repository root, after the M3.1 build setup, run

```sh
cmake --build build/release
ctest --test-dir build/release --output-on-failure
build/release/simulate_loss --loss 0.10 --max-delay-ms 0
build/release/simulate_loss --loss 0.10 --max-delay-ms 249
build/release/simulate_loss --loss 0.10 --max-delay-ms 299
```

Each row uses the defaults `--windows 10000 --trials 5 --seed 42` on the
M3.1 Mac in Release. Each trial seeds separate `std::mt19937` streams for
loss and delay with the base seed, zero-based trial index and stream ID
(0 or 1). Both draws occur for every packet, even when dropped. This pairs
losses across timing scenarios. C++ library implementations can differ in
how they transform random numbers into samples.

| Packet loss | D (ms) | Complete / 50,000 | Predicted | Measured | Trial range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 50,000 | 100% | 100% | 100–100% |
| 10% | 0 | 32,732 | 65.610% | 65.464% | 64.88–66.26% |
| 10% | 249 | 32,732 | 65.610% | 65.464% | 64.88–66.26% |
| 10% | 299 | 15,784 | 31.641% | 31.568% | 31.31–31.94% |
| 20% | 0 | 20,416 | 40.960% | 40.832% | 40.30–41.63% |
| 100% | 0 | 0 | 0% | 0% | 0–0% |

At 10% configured loss, the same 20,141 of 200,000 packets dropped in
each run. With `D = 249`, 44,714 requests had timely packets arrive out of
index order, including incomplete requests. Coverage held steady. Ties
preserve index order. With `D = 299`, another 29,912 surviving packets
missed the deadline. Each packet counts as dropped, late or on time.

All seven CTest targets passed in Release and in Debug with both sanitizers.
The [simulation tests](../tests/simulation_test.cpp) cover expiry, ties,
reordering, repeatability and agreement with theory. These results describe
independent simulated losses. Bursty losses, real network latency and
classification performance require separate measurements.

## M5.1 · Inference under packet loss

How often does a requested observation produce the correct activity?
The [evaluation](../tools/evaluate_replay.py) fits one scaler and logistic
regression per M2.3 participant fold, then exports that model once. The
[C++ replay probe](../tests/replay_probe.cpp) receives only the held-out
sensor windows, model and network settings. It packetizes each window and
calls the M3.3 classifier only on the reassembler's complete output.
An expired request returns ID 0. Actual activity IDs run from 1 through 6.
Python checks every request ID and compares every returned prediction with
scikit-learn on the corresponding original window.

Use the M3.1 Release build and the pinned UCI HAR training split. The
two simulator commands repeat the M4.4 synthetic delay experiment with a
configurable deadline. The last command uses recorded measurements.

```sh
cmake --build build/release
build/release/simulate_loss --loss 0.10 --max-delay-ms 299 --deadline-ms 300
build/release/simulate_loss --loss 0.10 --max-delay-ms 299 --deadline-ms 500
.venv/bin/python -m tools.evaluate_replay build/release/replay_probe
```

With delays of 0–299 ms, both 300 and 500 ms admit every surviving packet.
Both reconstructed 32,732 of 50,000 synthetic requests (65.464%). Increasing
the deadline can extend the wait for a missing packet. The simulation
uses virtual time and leaves actual device latency unmeasured.

For recorded replay, each scenario uses 7,352 held-out windows across five
network trials (36,760 requests). The official test split stays reserved.
Seed 42 and stream index `5 * trial + fold` (both zero-based) pair the
same drops across timing scenarios. Each fold has its own stream. The
range below describes variation across network trials on the same people.

| Loss | Max delay / deadline (ms) | Returned | Correct | Accuracy | Coverage | Correct/request | Trial range for correct/request |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0 / 250 | 36,760 | 31,510 | 85.72% | 100% | 85.72% | 85.72–85.72% |
| 10% | 0 / 250 | 24,178 | 20,748 | 85.81% | 65.77% | 56.44% | 55.62–57.56% |
| 10% | 249 / 250 | 24,178 | 20,748 | 85.81% | 65.77% | 56.44% | 55.62–57.56% |
| 10% | 299 / 250 | 11,774 | 10,099 | 85.77% | 32.03% | 27.47% | 27.19–28.10% |
| 10% | 299 / 300 | 24,178 | 20,748 | 85.81% | 65.77% | 56.44% | 55.62–57.56% |
| 100% | 0 / 250 | 0 | 0 | undefined | 0% | 0% | 0–0% |

Accuracy divides correct predictions by returned predictions. Coverage
divides returned predictions by requests. Their product gives correct
predictions per request whenever at least one prediction is returned.
With total loss, the direct count still gives zero correct per request.

All returned C++ labels matched Python. The three 10% scenarios with no
late packets returned exactly the same rows. Accuracy varies slightly with
the subset of windows that survive. The network simulation assumes
independent losses and does not attempt recovery.

Release and Debug with AddressSanitizer and UndefinedBehaviorSanitizer
produced the same counts and trial ranges on the M3.1 Mac. All eight
CTest checks passed in both builds, and all 21 Python tests passed.

## M5.2 · CPU benchmarks

How long does one prediction take once a window is available?
The [driver](../tools/benchmark.py) fits the M2.2 logistic regression once
and exports a 4,406-byte text model. It uses the same 1,420 held-out UCI HAR
training windows from participants 14, 15, 19 and 25 in dataset order for
every pass. The test split stays reserved.

After the [M3.1 Release setup](#m31--native-window-statistics), run from the
project root. On macOS, prefix the last command with `/usr/bin/time -l` for
whole-command resource statistics.

```sh
cmake --build build/release --parallel 4
ctest --test-dir build/release --output-on-failure
.venv/bin/python -B -m tools.benchmark build/release/stride_benchmark
```

1. Start with one in-memory 128 × 6 float32 window. Both paths compute
   features, scaling, six scores, softmax probabilities and an activity ID.
   [Native replay](../native/benchmark.cpp) also encodes four packets, orders
   them by simulated arrival (2, 0, 3, 1), decodes and assembles them, and
   checks all reconstructed samples. All packets arrive before the deadline.
2. Rotate the three paths across six trials. Each trial begins with a full
   warmup pass per path. Measure individual calls with Python's
   `perf_counter_ns` or C++ `steady_clock`. Pool 8,520 call times per path
   for the percentiles. The p50 range spans the six trial medians.
3. Time a separate serial pass per path with one clock pair. Divide 1,420
   by the pass duration in seconds for throughput. Keep training, process
   startup, file I/O, verification against Python and printing outside the
   timers. The replay clock measures computation only. It excludes sockets,
   sensor acquisition and waiting for the simulated arrivals.
4. Require every predicted label to match scikit-learn and every probability
   to agree within `1e-12` absolute tolerance. All three paths returned
   1,420 predictions with 1,146 correct (80.70% accuracy, 100% coverage,
   80.70% correct per request). The five-fold accuracy is a separate result.

Measured on Apple M2, 16 GiB, arm64 macOS 26.5.1, Apple Clang 21.0.0,
CMake 4.2.3, Release `-O3 -DNDEBUG -std=c++20` with M3.1 SDK headers.
Python 3.15.3, NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.10.0 used
their default thread settings. One caller issued one window at a time.

| Path | p50 µs | p95 µs | p99 µs | p50 range µs | Median windows/s (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python | 238.62 | 245.50 | 265.48 | 237.46–240.88 | 4,152 (4,099–4,192) |
| C++ | 2.54 | 2.62 | 2.67 | 2.54–2.54 | 393,198 (389,985–393,597) |
| C++ replay and inference | 4.17 | 4.79 | 4.92 | 4.17–4.21 | 242,011 (241,293–242,276) |

The Python timing includes per-call NumPy and scikit-learn overhead.
These measurements apply to this batch size, model and machine. Even the
Python p99 was below 0.3 ms. The separate 250 ms deadline applies to
reassembly. Increasing inference speed alone cannot restore a missing packet.

For the complete command, macOS reported 11.03 s elapsed, 10.63 s user CPU,
0.47 s system CPU (about one core on average) and 270.6 MiB maximum resident
set size. These figures include loading the dataset, fitting and validation.
They cannot isolate memory used by a deployed model.

Release and sanitizer builds agreed on all held-out predictions and
rejected empty, partial, nonfinite and oversized inputs. All eight CTest
checks passed in both builds and all 24 Python tests passed.

### Why batch-one latency differs

The original 93.94× ratio compares two implementations on this workload.
To isolate the scoring step, repeat the six-trial protocol above, replacing
the replay arm with a second call to `python_trial`. In that arm, keep
feature extraction, label selection and SciPy softmax unchanged. Bind the
fitted arrays before timing and replace `model.decision_function(x)` with
`((x - mean) / scale) @ weights_T + bias`, where `x` is one row of 24
features and `weights_T` is the classifier's transposed coefficient matrix.

| Full prediction path | p50 µs | Trial median range µs |
| --- | ---: | ---: |
| Python with scikit-learn pipeline | 237.375 | 236.458–237.833 |
| Python with direct NumPy scoring | 42.792 | 42.708–42.958 |
| C++ | 2.542 | 2.542–2.584 |

All labels matched and probabilities agreed within the original tolerance.
The substitution closed 82.9% of the median gap. It changes several costs
together, including estimator dispatch, validation and array handling.
Separately timing the stages on precomputed inputs gave medians of 29.79 µs
for NumPy feature extraction, 183.54 µs for pipeline scoring, 3.83 µs for
direct scoring and 8.04 µs for label selection and softmax. Independent
medians need not sum to the full prediction time.

For an offline throughput check, use the original pipeline with row-wise
argmax and softmax, 44 batches of 32 and a final batch of 12. Six warmed
passes over all 1,420 windows gave 50,958 windows/s at the median, versus
4,129 at batch one. This excludes the time a live system would spend
waiting to fill a batch.

## M6.1 · RunPod, SSH and CUDA

### Local checks

Run [the device check](../tools/check_device.py) from the repository root.
It computes the sum of squares of `[1, 2, 3]` and differentiates it. Both the
loss and gradient must reside on the requested device before reading them
back. This checks execution only. At M6.1 the training code ran on CPU.

```sh
.venv/bin/python tools/check_device.py cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python tools/check_device.py mps
ssh-keygen -E sha256 -lf ~/.ssh/id_ed25519_stride_runpod.pub
```

Apple M2, Python 3.15.3 and PyTorch 2.16.0 returned `14.0` and
`[2.0, 4.0, 6.0]` on CPU and MPS. Requesting CUDA exited with an error as
expected on this Mac.

Match the public key to [Credentials → SSH Public Keys](https://docs.runpod.io/get-started/credentials).
Compare the full SHA-256 fingerprint. Only add the `.pub` key if missing.
No RunPod API key is needed for SSH. OpenSSH parsed the example below
offline with `ssh -G` and selected only the dedicated identity. This checks
client settings without authenticating to a server.

### Review the quote before renting

In the [Pod configuration](https://docs.runpod.io/get-started), compare
one on-demand RTX 3090 or 4090 in Secure Cloud with the official RunPod
PyTorch template. The first check only needs one NVIDIA GPU, SSH and the
template's installed PyTorch. Disable Jupyter, expose only TCP port 22,
require a public IP and use a volume disk if persistent storage is required.
Skip network and global volumes.

Review the running and stopped costs including storage. Agree on a budget
and termination time before deploying or queuing a Pod. Check that
[auto-pay](https://docs.runpod.io/accounts-billing/billing) is off.

### Rehearse the automatic stop and SSH locally

Run `.venv/bin/python -m tools.runpod_plan` to preview the RTX 4090 request.
On the development Mac, `.venv/bin/python -I -B -S .local/stride_gpu.py` also
checks the deadline and rejects queued requests before submission. Both
previews run offline, set no timer and leave the console draft unchanged.
The preview uses the selected image tag. Check the image and price again
before any rental. The quoted GPU and temporary disk together cost about
$0.90/hour, or $0.45 for 30 minutes at that rate.

RunPod's [stop time](https://docs.runpod.io/pods/pod-lifecycle) applies to
one run. Set it 28 minutes from submission in UTC, allowing two minutes
for shutdown. RunPod typically stops within about 90 seconds of the deadline.
This is a time target, with no guaranteed dollar ceiling. A disconnected Mac
does not cancel the server-side deadline. A resumed Pod needs a new deadline.

Keep the SSH profile below in the Git-ignored `.local/stride-runpod.conf`
with mode `600`. The example destination cannot reach a Pod. Inspect the
profile with `ssh -G -F .local/stride-runpod.conf stride-runpod` offline.

```sshconfig
Host stride-runpod
    HostName stride-runpod.invalid
    Port 2222
    User root
    IdentityFile ~/.ssh/id_ed25519_stride_runpod
    IdentitiesOnly yes
    IdentityAgent none
    ForwardAgent no
    PreferredAuthentications publickey
    HostKeyAlgorithms ssh-ed25519
    StrictHostKeyChecking ask
```

### One paid CUDA check, only after explicit approval

The [session launcher](../tools/runpod_session.py) takes a local credential
reader. On the development Mac, the Git-ignored `.local/stride_gpu.py` supplies
it from Keychain. This entry point is specific to that Mac. Use a key limited
to `pods:read` and `pods:write`. Keep it off the Pod and out of Git.

1. Recheck availability and the $0.90/hour total in the console. Leave
   **Deploy Pod** untouched. Run
   `.venv/bin/python -I -B -S .local/stride_gpu.py --deploy` in a terminal.
   Enter cancels. Typing `RENT 4090` authorizes one paid request.
2. The launcher checks for matching Pods and pending orders, then sends
   [one create request](https://docs.runpod.io/api-reference-v2/pods/create-a-pod)
   with a fresh UTC deadline. RunPod's 24-hour idempotency key guards
   against duplicate submissions of this trial. There is no automatic retry.
3. Require `VERIFIED: stopAt`. A separate [GET](https://docs.runpod.io/api-reference-v2/pods/get-a-pod)
   checks the exact deadline, GPU, image, ports, storage and compute rate
   (at most $0.89/hour, checked **after** creation). If verification fails,
   the launcher requests a stop for the newly returned ID and checks its state.
   If the result is uncertain or the terminal disconnects, open **Pods**
   immediately, stop the new `stride-gpu` if active and confirm it stopped.
   Never resubmit to check status.

### Investigate a rejected request without a rental

The first create returned HTTP 400 before a Pod ID was received. The
original response detail was discarded. A subsequent read found no matching
Pod or pending order. Reconstructing the request offline confirmed a 1,680 s
interval, no queue and the expected HTTP headers. The [image tag](https://hub.docker.com/v2/namespaces/runpod/repositories/pytorch/tags/3.1.1-cu1320-torch280-ubuntu2404)
was listed for Linux amd64. These checks cannot establish host availability
at submission time. The rejection cause remains unknown.

On 2026-12-23, one manually confirmed retry returned `RUNNING` for a Secure
Cloud RTX 4090 at $0.89/hour plus temporary disk. The follow-up read verified
`stopAt` exactly 1,680 seconds after submission. A separately approved
`PATCH` extended that same running Pod's deadline by 30 minutes. A second
read verified the updated deadline 58 minutes from submission. The launcher
still defaults to 28 minutes. After a manual stop, the API reported `EXITED`,
no mounted volumes and no pending Pod orders. The billing console showed
zero current spend. This run verified scheduling and manual shutdown. It
ended too early to test whether the deadline itself would stop the Pod.

To check without submitting another rental on the development Mac, run
`.venv/bin/python -I -B -S .local/stride_gpu.py --status`. It only reads
[queued requests](https://docs.runpod.io/api-reference-v2/pods/list-queued-pods)
and [Pods](https://docs.runpod.io/api-reference-v2/pods/list-pods). The result
describes current inventory for `stride-gpu`, independent of billing history.

Run `.venv/bin/python -B -m unittest discover -s tests -p 'test_runpod*.py'`
to test the launcher with mock responses. The [create API](https://docs.runpod.io/api-reference-v2/pods/create-a-pod)
can return 400 for a request rule or a placement failure. If the cause is
unclear, give [RunPod support](https://contact.runpod.io/hc/en-us/requests/new)
the UTC submission time, method, endpoint and HTTP status privately. The
launcher prints those details and recognized error categories without
printing response bodies. Keep keys, headers and account details out of logs.
For capacity issues, recheck the GPU and CUDA requirement together. For a
rule violation, correct the identified field and rerun the offline checks.
Neither case authorizes a retry.

### Verify the host and CUDA

On 2026-12-23 the Pod web terminal reported one GeForce RTX 4090 with
24,564 MiB, driver 595.112.13 and CUDA driver support through 13.2.
PyTorch `2.8.0+cu129` reported CUDA available and identified the same GPU.
The SSH host fingerprint matched the one obtained through the web terminal.
Stride's device check returned `PASS cuda:0` with loss `14.0` and gradient
`[2.0, 4.0, 6.0]`, matching the CPU and MPS results exactly. This verifies
forward and backward execution on the GPU. Model training and throughput
measurements are separate experiments.

1. In the authenticated [web terminal](https://docs.runpod.io/pods/connect-to-a-pod),
   run `ssh-keygen -E sha256 -lf /etc/ssh/ssh_host_ed25519_key.pub`.
   This fingerprint identifies the server. The Mac key identifies the client.
2. Replace `HostName` and `Port` in the local profile with the public IP and
   external port from **Connect → [SSH over exposed TCP](https://docs.runpod.io/pods/configuration/use-ssh)**.
   Accept the first SSH prompt only on an exact match to the server fingerprint.
   Stop on a missing or changed key. Check the driver, then stream only the
   device check to the Pod.

```sh
ssh -F .local/stride-runpod.conf stride-runpod nvidia-smi
ssh -F .local/stride-runpod.conf -o StrictHostKeyChecking=yes stride-runpod 'python - cuda' < tools/check_device.py
```

Record the GPU, driver, Python, PyTorch and CUDA build versions and require
`PASS cuda:0` with the same values as CPU. Copy any outputs back before
stopping, since the temporary disk is erased on stop. Stop early once done.
Verify `EXITED`, check the attached volumes and confirm the billing console's
current spend rate. The [API compute rate](https://docs.runpod.io/api-reference-v2/pods/get-a-pod)
remains visible after stopping. With only a [temporary container disk](https://docs.runpod.io/pods/pricing),
termination is optional. A retained volume disk still incurs charges.

## M6.2 · Local neural models

Does a model that sees the order of the sensor readings improve activity
recognition for unseen participants? Compare the original [MLP](../tools/mlp.py)
and a [temporal CNN](../tools/cnn.py) using a [shared training loop](../tools/neural.py).
The C++ inference and packet replay paths still use logistic regression.

### Reproduce on the development Mac

```sh
.venv/bin/python -m tools.mlp --device cpu
.venv/bin/python -m tools.cnn --device cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.mlp --device mps
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.cnn --device mps
```

Apple M2, Python 3.15.3, PyTorch 2.16.0, float32 and the
[pinned dependencies](../requirements.txt). The commands use only the
checksum-verified UCI HAR training split and the five [M2.3 participant
folds](#m23--participant-grouped-validation). Each fit starts from seed 42,
uses Adam at 0.001 for 30 epochs and scores the final epoch. Models stay in
memory. The official test split remains reserved. Use `--epochs 1` for a
short check. A requested unavailable device fails before data loading.
Full CUDA training remains untested.

### What to review

1. **Scaling.** Fit one mean and scale per MLP feature or per CNN channel
   on training rows only. In fold 1 the CNN scaler sees 5,932 × 128 samples
   per channel. Using one scale per channel retains differences in gravity
   between windows. Validation reuses those fitted statistics.
2. **Batching.** Initialize each model on CPU, move it to the target device,
   then construct Adam. Shuffle indices on CPU once per epoch and transfer
   the permutation. Fold 1 has 92 full batches of 64 and one of 44. Weight
   the mean loss of each batch by its size and read the sum back once per
   epoch. Different model sizes consume different random draws at initialization.
3. **Classification.** Cross-entropy takes six raw scores and labels 0–5.
   At evaluation, apply softmax, move probabilities back to CPU and map
   predictions to UCI IDs 1–6. Reject non-finite probabilities before taking
   the maximum. Otherwise an all-NaN row could count as a walking prediction.
   Each window receives one held-out prediction.

The MLP uses 998 parameters and a 32-unit ReLU layer. The CNN uses 13,782
parameters. All three convolutions use a width of five, stride one and two
padding samples per side. Each ReLU keeps positive responses and zeros the
rest. Max pooling keeps the larger response from each adjacent pair.

| CNN stage | Shape for a batch of 64 |
| --- | --- |
| UCI windows → transpose to channels first | 64 × 128 × 6 → 64 × 6 × 128 |
| Convolution, ReLU, max pool | 64 × 16 × 64 |
| Convolution, ReLU, max pool | 64 × 32 × 32 |
| Convolution and ReLU | 64 × 64 × 32 |
| Average over time → linear classifier | 64 × 64 → 64 × 6 |

One interior response in the last convolution sees 32 input samples
(0.64 seconds at 50 Hz). Averaging summarizes the responses across the
2.56-second window. Transposing the time and channel axes preserves each
sensor's timeline. Reshaping directly to channels first would scramble it.

### Validation results

| Model and device | Correct / requests | Accuracy on predictions | Coverage | Correct / request | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression, CPU (M2.3) | 6,302 / 7,352 | 85.72% | 100% | 85.72% | 0.8516 |
| MLP, CPU | 6,289 / 7,352 | 85.54% | 100% | 85.54% | 0.8492 |
| MLP, MPS | 6,289 / 7,352 | 85.54% | 100% | 85.54% | 0.8492 |
| CNN, CPU | 6,489 / 7,352 | 88.26% | 100% | 88.26% | 0.8845 |
| CNN, MPS | 6,488 / 7,352 | 88.25% | 100% | 88.25% | 0.8846 |

| Fold | CPU MLP accuracy | CPU CNN accuracy | MPS CNN accuracy |
| --- | ---: | ---: | ---: |
| 1 | 81.27% | 87.54% | 87.46% |
| 2 | 77.89% | 76.76% | 77.04% |
| 3 | 94.71% | 91.88% | 92.10% |
| 4 | 90.07% | 92.98% | 92.70% |
| 5 | 84.09% | 91.57% | 91.39% |

The refactored CPU MLP reproduced all six probabilities for every held-out
window from the previous CPU implementation (maximum absolute difference 0).
The CPU CNN classified 200 more windows correctly than the MLP (+2.72 percentage
points overall) but lost accuracy on folds 2 and 3. Counting errors in both
directions gives the following breakdown.

| Activity pair | CPU MLP | CPU CNN | Change in errors |
| --- | ---: | ---: | ---: |
| Walking and upstairs | 171 + 215 = 386 | 56 + 31 = 87 | −299 |
| Sitting and standing | 158 + 197 = 355 | 261 + 272 = 533 | +178 |

The first count in each cell is the number of times the model predicted
the second activity for the first. The second count is the reverse.
On fold 2 alone the CNN confused sitting and standing 237 times.
Inspect posture errors before changing the native inference path. This single-seed
comparison changes both representation and model capacity. It cannot
isolate the effect of sample order or establish a hardware speedup.
