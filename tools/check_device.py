"""Verify PyTorch forward and backward execution on one requested device."""

import argparse
import platform

import torch


def check_device(backend: str) -> None:
    if backend == "cuda" and (not torch.cuda.is_available() or torch.version.cuda is None):
        raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and PyTorch build.")
    if backend == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Check the Mac and PyTorch build.")

    x = torch.tensor([1.0, 2.0, 3.0], device=backend, requires_grad=True)
    loss = x.square().sum()
    loss.backward()
    if x.grad is None or loss.device.type != backend or x.grad.device != loss.device:
        raise RuntimeError(f"Expected both loss and gradient on {backend}")

    value = loss.item()
    gradient = x.grad.tolist()
    if value != 14.0 or gradient != [2.0, 4.0, 6.0]:
        raise RuntimeError(f"Unexpected loss {value} or gradient {gradient}")
    if backend == "cuda":
        print(f"GPU {torch.cuda.get_device_name(x.device)} | CUDA build {torch.version.cuda}")
    print(f"PASS {loss.device} | loss {value} | gradient {gradient}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    print(
        f"{platform.system()} {platform.machine()} | Python {platform.python_version()} "
        f"| PyTorch {torch.__version__}"
    )
    try:
        check_device(args.backend)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
