import unittest

import numpy as np
import torch

from tools.mlp import ActivityMLP, predict_proba, train_mlp


class MLPTests(unittest.TestCase):
    def test_forward_matches_relu_and_two_matrix_products(self):
        model = ActivityMLP()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 998)
        x = torch.linspace(-1, 1, 48).reshape(2, 24)
        hidden = x @ model.hidden.weight.T + model.hidden.bias
        expected = hidden.clamp_min(0) @ model.output.weight.T + model.output.bias
        torch.testing.assert_close(model(x), expected)

    def test_cross_entropy_gradient_for_one_window(self):
        # Equal scores give each class 1/6 probability. Standing is index 4.
        scores = torch.zeros(1, 6, requires_grad=True)
        loss = torch.nn.functional.cross_entropy(scores, torch.tensor([4]))
        loss.backward()
        expected = torch.full_like(scores, 1 / 6)
        expected[0, 4] -= 1
        torch.testing.assert_close(scores.grad, expected)

    def test_learns_six_patterns_with_an_incomplete_last_batch(self):
        labels = np.tile(np.arange(1, 7), 20)
        X = np.eye(24)[labels - 1]
        model, scaler, losses = train_mlp(X, labels)
        self.assertLess(losses[-1], losses[0])
        self.assertFalse(model.training)
        probabilities = predict_proba(model, scaler, X)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(probabilities.argmax(axis=1) + 1, labels)

    def test_scaling_and_predictions_are_repeatable(self):
        X = np.arange(6 * 24).reshape(6, 24)
        labels = np.arange(1, 7)
        held_out = X[:1] + 1000
        first, scaler, _ = train_mlp(X, labels, epochs=2)
        second, other, _ = train_mlp(X, labels, epochs=2)
        expected = predict_proba(first, scaler, held_out)
        np.testing.assert_allclose(scaler.mean_, X.mean(axis=0))
        np.testing.assert_allclose(predict_proba(second, other, held_out), expected)

    def test_rejects_invalid_training_inputs(self):
        X = np.ones((6, 24))
        labels = np.arange(1, 7)
        with self.assertRaises(ValueError):
            train_mlp(X, labels, epochs=0)
        with self.assertRaises(ValueError):
            train_mlp(X, labels[:-1])
        with self.assertRaises(ValueError):
            train_mlp(X[:0], labels[:0])
