import unittest

import numpy as np

from tools.baseline import fit_first_fold
from tools.features import FEATURE_NAMES


class BaselineTests(unittest.TestCase):
    def setUp(self):
        # Each synthetic participant contributes one window for each activity.
        self.subjects = np.repeat(np.arange(10), 6)
        self.y = np.tile(np.arange(1, 7), 10)
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(len(self.y), len(FEATURE_NAMES)))
        self.X[:, 0] = 3.0  # A constant sensor feature must stay finite.

    def test_group_split_and_training_only_scaling(self):
        model, train, valid = fit_first_fold(self.X, self.y, self.subjects)
        self.assertTrue(set(self.subjects[train]).isdisjoint(self.subjects[valid]))
        np.testing.assert_array_equal(np.sort(np.r_[train, valid]), np.arange(len(self.y)))
        scaler = model.named_steps["scale"]
        np.testing.assert_allclose(scaler.mean_, self.X[train].mean(axis=0))
        np.testing.assert_allclose(scaler.var_, self.X[train].var(axis=0))
        np.testing.assert_array_equal(scaler.transform(self.X[valid])[:, 0], 0.0)

    def test_validation_outliers_cannot_change_fit(self):
        model, _, valid = fit_first_fold(self.X, self.y, self.subjects)
        changed = self.X.copy()
        changed[valid] += 1000
        refit, _, _ = fit_first_fold(changed, self.y, self.subjects)
        np.testing.assert_allclose(model.predict_proba(self.X), refit.predict_proba(self.X))

    def test_probabilities_match_softmax(self):
        model, _, valid = fit_first_fold(self.X, self.y, self.subjects)
        rows = self.X[valid]
        z = model.named_steps["scale"].transform(rows)
        classifier = model.named_steps["classifier"]
        scores = z @ classifier.coef_.T + classifier.intercept_
        # Subtracting the row maximum prevents overflow without changing softmax.
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        expected = weights / weights.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(model.predict_proba(rows), expected)
        np.testing.assert_array_equal(model.predict(rows), model.classes_[expected.argmax(axis=1)])

    def test_too_few_participants(self):
        with self.assertRaises(ValueError):
            fit_first_fold(self.X, self.y, self.subjects % 4)
