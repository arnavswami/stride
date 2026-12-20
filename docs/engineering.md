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

Future C++ inference should accept the same window from either local acquisition
or UDP reassembly. Compare both implementations on identical windows before
measuring network effects. The current Python baseline runs in memory on CPU.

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
