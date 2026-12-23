import unittest
from unittest.mock import patch

from tools.check_device import check_device


class DeviceTests(unittest.TestCase):
    def test_forward_and_backward_on_cpu(self):
        with patch("builtins.print") as report:
            check_device("cpu")
        report.assert_called_once_with("PASS cpu | loss 14.0 | gradient [2.0, 4.0, 6.0]")

    def test_missing_accelerator_fails_instead_of_using_cpu(self):
        for backend, probe in (("cuda", "torch.cuda"), ("mps", "torch.backends.mps")):
            with self.subTest(backend=backend), patch(f"{probe}.is_available", return_value=False):
                with self.assertRaisesRegex(RuntimeError, f"{backend.upper()} unavailable"):
                    check_device(backend)

    def test_cuda_requires_an_nvidia_build(self):
        with patch("torch.cuda.is_available", return_value=True), patch("torch.version.cuda", None):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                check_device("cuda")
