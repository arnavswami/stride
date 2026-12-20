import unittest

import numpy as np

from tools.features import FEATURE_NAMES, extract_features


class FeatureTests(unittest.TestCase):
    def test_hand_worked_example_and_column_order(self):
        windows = np.zeros((1, 128, 6), dtype=np.float32)
        windows[0, :, 0] = np.tile([0, 1, 2, 1], 32)
        windows[0, :, 5] = -3

        row = extract_features(windows)[0]
        self.assertEqual(row.shape, (24,))
        self.assertEqual(FEATURE_NAMES[6], "total_acc_x_std")
        np.testing.assert_allclose(row[[0, 6, 12, 18]], [1, np.sqrt(0.5), 0, 2])
        np.testing.assert_array_equal(row[[5, 11, 17, 23]], [-3, 0, -3, -3])

    def test_each_row_matches_its_own_window(self):
        windows = np.arange(2 * 128 * 6, dtype=np.float32).reshape(2, 128, 6)
        rows = extract_features(windows)
        self.assertEqual(rows.shape, (2, 24))
        for index in range(2):
            single = extract_features(windows[index:index + 1])
            np.testing.assert_array_equal(rows[index], single[0])

    def test_rejects_incomplete_or_transposed_windows(self):
        for shape in ((128, 6), (1, 127, 6), (1, 6, 128), (1, 128, 5)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                extract_features(np.zeros(shape))

    def test_rejects_nonfinite_readings(self):
        for value in (np.nan, np.inf, -np.inf):
            windows = np.zeros((1, 128, 6))
            windows[0, -1, -1] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                extract_features(windows)
