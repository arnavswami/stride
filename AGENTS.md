# Stride engineering conventions

- Keep responses concise. Explain unfamiliar C++ concepts in plain language.
- Use Python 3.15 from `.venv` and C++20. Prefer the standard libraries and
  existing dependencies. Justify new dependencies and pin direct Python versions.
- Work one milestone at a time. Agree on acceptance criteria, make the smallest
  testable change, review results and suggest a commit message. Wait before
  starting the next milestone. Keep the README accurate.
- Keep `docs/engineering.md` current with design decisions, reproducible
  experiment settings and verified results. Omit transcripts and routine logs.
- Establish a CPU baseline. Keep inference independent of transport so local
  and UDP inputs use the same logic. Use explicit ownership and bounded buffers.
- Add tests for changed behavior and edge cases. Run relevant tests and report
  failures or skipped checks. Compare native results with the Python baseline.
- Record dataset versions, participant splits, preprocessing, random seeds and
  environment details so others can reproduce experiments.
- Group validation folds by participant. Fit preprocessing on each training
  fold only. Reserve the official test set for final evaluation.
- Benchmark on fixed inputs with warmup and repeated runs. Report hardware,
  build flags, timing variability and any change in recognition accuracy.
- Report accuracy on returned predictions, coverage across requests and
  correct predictions per request separately. Label theoretical estimates.
- Keep datasets under `data/`. Keep credentials and private recordings out of
  source, logs and examples. Never publish raw data or build artifacts.
- Never commit, push or provision paid resources without an explicit request
  for that action.
