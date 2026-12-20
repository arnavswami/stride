import unittest

import numpy as np

from tools.baseline import build_model
from tools.evaluate import evaluate, ranked_pairs
from tools.features import FEATURE_NAMES


class EvaluationTests(unittest.TestCase):
    def test_every_prediction_comes_from_a_participant_disjoint_fit(self):
        rng = np.random.default_rng(42)
        subjects = np.repeat(np.arange(11), 6)
        y = np.tile(np.arange(1, 7), 11)
        X = rng.normal(size=(len(y), len(FEATURE_NAMES)))
        predictions, folds = evaluate(X, y, subjects)

        self.assertEqual(len(folds), 5)
        np.testing.assert_array_equal(np.sort(np.concatenate(folds)), np.arange(len(y)))
        for valid in folds:
            train = np.ones(len(y), dtype=bool)
            train[valid] = False
            self.assertTrue(set(subjects[train]).isdisjoint(subjects[valid]))
            reference = build_model().fit(X[train], y[train])
            np.testing.assert_array_equal(predictions[valid], reference.predict(X[valid]))

    def test_pairs_combine_both_directions_and_exclude_correct_predictions(self):
        counts = np.array([[90, 4, 7], [5, 80, 1], [0, 2, 70]])
        self.assertEqual(ranked_pairs(counts), [(0, 1, 9), (0, 2, 7), (1, 2, 3)])
