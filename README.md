# Stride — Real-Time Human Activity Recognition

Stride aims to recognize activities such as walking, climbing stairs and
sitting from smartphone accelerometer and gyroscope readings. The project
will measure how packet loss and limited compute affect recognition accuracy,
prediction coverage and latency.

## Planned architecture

- Python 3.15 will train a logistic regression baseline on UCI HAR sensor
  windows and compare it with neural networks using participant-grouped validation.
- C++20 will process sensor windows and run inference independently of the
  UDP receiver. Tests will compare native predictions with Python results.
- A Swift app will capture motion with Core Motion and either classify it
  on the iPhone or stream samples to a remote receiver.

## Development status

Stride downloads and validates [UCI HAR](https://doi.org/10.24432/C54S4K)
(Reyes-Ortiz et al., CC BY 4.0). Training, inference and streaming are planned.

## Python setup on macOS

```sh
python3.15 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python tools/uci_har.py
```
