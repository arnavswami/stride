import unittest

import numpy as np

from tools.evaluate_replay import check_rows, metrics


class ReplayTests(unittest.TestCase):
    def test_pool_counts_across_trials_with_different_coverage(self):
        y = np.array([1, 2, 3, 4])
        labels = np.array([[1, 2, 1, 0], [0, 2, 0, 0]])
        self.assertEqual(metrics(y, labels), (0.75, 0.5, 0.375))

    def test_total_loss_has_no_accuracy(self):
        y = np.array([1, 2])
        self.assertEqual(metrics(y, np.zeros((3, 2))), (None, 0.0, 0.0))

    def test_missing_or_unprocessed_requests_are_errors(self):
        y = np.array([1, 2])
        for labels in (np.array([[1]]), np.array([[1, -1]]), np.empty((0, 2))):
            with self.assertRaises(ValueError):
                metrics(y, labels)

    def test_only_complete_deliveries_may_return_the_clean_label(self):
        reference = np.array([3, 2, 1])
        rows = np.array([[0, 0, 0, 3], [1, 1, 0, 0], [2, 0, 1, 0]], dtype=float)
        np.testing.assert_array_equal(check_rows(rows, reference), [3, 0, 0])
        for i, label in ((0, 0), (0, 4), (1, 2), (2, 1)):
            invalid = rows.copy()
            invalid[i, 3] = label
            with self.assertRaises(AssertionError):
                check_rows(invalid, reference)
        with self.assertRaises(AssertionError):
            check_rows(rows[::-1], reference)
        rows[1, 2] = 4
        with self.assertRaises(ValueError):
            check_rows(rows, reference)
