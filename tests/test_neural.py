import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import torch

from tools.cnn import ActivityCNN
from tools.features import extract_features
from tools.mlp import ActivityMLP, train_mlp
from tools.neural import BATCH_SIZE, predict_proba, run_experiment, train_model


class NeuralTests(unittest.TestCase):
    def test_cnn_preserves_each_sensor_timeline_and_batch_of_one(self):
        model = ActivityCNN()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 13_782)
        windows = torch.arange(128 * 6, dtype=torch.float32).reshape(1, 128, 6)
        inputs = []
        model.filters[0].register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        scores = model(windows)
        self.assertEqual(scores.shape, (1, 6))
        self.assertEqual(inputs[0].shape, (1, 6, 128))
        for channel in range(6):
            torch.testing.assert_close(inputs[0][0, channel], windows[0, :, channel])
        with self.assertRaisesRegex(ValueError, "128 samples"):
            model(windows.transpose(1, 2))

    def test_cnn_scales_each_channel_using_only_training_samples(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(12, 128, 6)).astype(np.float32)
        train[:, :, 0] = 1.0
        labels = np.tile(np.arange(1, 7), 2)
        model, scaler, losses = train_model(
            ActivityCNN, train, labels, epochs=2, device=torch.device("cpu")
        )
        held_out = train[:1] + 10
        probabilities = predict_proba(model, scaler, held_out)
        self.assertEqual(probabilities.shape, (1, 6))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(scaler.mean_, train.mean(axis=(0, 1), dtype=np.float64))
        np.testing.assert_allclose(scaler.var_, train.var(axis=(0, 1), dtype=np.float64))
        self.assertEqual(scaler.scale_[0], 1)
        self.assertTrue(np.isfinite(losses).all())
        self.assertFalse(model.training)

    def test_single_row_tail_counts_once_in_mean_loss(self):
        labels = np.ones(BATCH_SIZE + 1, dtype=int)
        labels[-1] = 6
        rows = np.zeros((len(labels), 24))
        # Freeze weights so the two batches can be checked against one full pass.
        with patch("tools.neural.LEARNING_RATE", 0.0):
            model, scaler, losses = train_mlp(rows, labels, epochs=1)
        probabilities = predict_proba(model, scaler, rows)
        expected = -np.log(probabilities[np.arange(len(labels)), labels - 1]).mean()
        self.assertAlmostEqual(losses[0], float(expected), places=5)

    def test_invalid_scores_cannot_count_as_a_prediction(self):
        rows = np.zeros((1, 24))
        model, scaler, _ = train_mlp(rows, np.array([1]), epochs=1)
        with torch.no_grad():
            model.output.bias[0] = torch.nan
        with self.assertRaisesRegex(FloatingPointError, "Non-finite"):
            predict_proba(model, scaler, rows)

    def test_unavailable_device_exits_before_loading_data(self):
        for model in (ActivityMLP, ActivityCNN):
            with (
                self.subTest(model=model),
                patch("tools.neural.open_dataset") as load,
                patch.object(sys, "argv", ["train", "--device", "cuda"]),
                patch("torch.cuda.is_available", return_value=False),
                redirect_stderr(StringIO()) as err,
            ):
                with self.assertRaises(SystemExit):
                    run_experiment(model)
                self.assertIn("CUDA unavailable", err.getvalue())
                load.assert_not_called()

    def test_both_commands_fit_only_other_participants_and_cover_each_row(self):
        subjects = np.repeat(np.arange(5), 6)
        labels = np.tile(np.arange(1, 7), 5)
        windows = np.random.default_rng(42).normal(size=(30, 128, 6)).astype(np.float32)
        for model, features in ((ActivityMLP, extract_features), (ActivityCNN, None)):
            with (
                self.subTest(model=model),
                patch.object(sys, "argv", ["train", "--epochs", "1"]),
                patch("tools.neural.open_dataset") as dataset,
                patch("tools.neural.load_split", return_value=(windows, labels, subjects)) as load,
                patch("tools.neural.train_model", wraps=train_model) as fit,
                patch("tools.neural.report_results") as report,
                redirect_stdout(StringIO()),
            ):
                run_experiment(model, features)
                load.assert_called_once_with(dataset.return_value.__enter__.return_value, "train")
                _, predictions, _, folds = report.call_args.args
                self.assertTrue(np.isin(predictions, np.arange(1, 7)).all())
                np.testing.assert_array_equal(np.sort(np.concatenate(folds)), np.arange(len(labels)))
                inputs = windows if features is None else features(windows)
                self.assertEqual(len(folds), 5)
                for call, valid in zip(fit.call_args_list, folds, strict=True):
                    self.assertEqual(call.kwargs["device"].type, "cpu")
                    train = ~np.isin(subjects, subjects[valid])
                    np.testing.assert_array_equal(call.args[1], inputs[train])
                    np.testing.assert_array_equal(call.args[2], labels[train])
