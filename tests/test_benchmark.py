import unittest

import numpy as np

from tools.benchmark import check_predictions, summarize


class BenchmarkTests(unittest.TestCase):
    def test_percentiles_use_individual_calls_and_rates_use_whole_passes(self):
        trials = [(np.array([1_000, 2_000]), 1_000_000),
                  (np.array([3_000, 4_000]), 2_000_000)]
        percentiles, medians, rates = summarize(trials)
        np.testing.assert_allclose(percentiles, [2.5, 3.85, 3.97])
        np.testing.assert_allclose(medians, [1.5, 3.5])
        np.testing.assert_allclose(rates, [2_000, 1_000])

    def test_reject_unusable_timings(self):
        for samples, elapsed in (([], 100), ([-1], 100), ([np.nan], 100), ([10], 0)):
            with self.subTest(samples=samples, elapsed=elapsed), self.assertRaises(ValueError):
                summarize([(np.array(samples), elapsed)])

    def test_discard_timings_when_predictions_drift(self):
        reference = np.array([[1, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1]])
        check_predictions(reference.copy(), reference)
        with self.assertRaises(ValueError):
            check_predictions(reference[:0], reference)
        for column in (0, 1):
            changed = reference.copy()
            changed[0, column] += 1e-6
            with self.assertRaises(AssertionError):
                check_predictions(changed, reference)
