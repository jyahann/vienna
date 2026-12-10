import unittest
from dataclasses import replace

import numpy as np

from vienna.market import HOUR_MS
from vienna.protocol import Protocol, walk_forward_ridge
from vienna.research_stats import holm


class ProtocolTests(unittest.TestCase):
    def test_label_at_or_after_refit_cannot_change_that_folds_predictions(self):
        time = np.arange(50) * HOUR_MS
        features = np.arange(50, dtype=float)[:, None]
        target = features[:, 0].copy()
        label_end = time + 4 * HOUR_MS
        decisions = np.arange(20, 35)
        protocol = replace(Protocol(), min_train_hours=8, refit_hours=5)
        revised = target.copy()
        revised[label_end >= time[20]] *= -100
        before = walk_forward_ridge(features, target, label_end, time, decisions, protocol)
        after = walk_forward_ridge(features, revised, label_end, time, decisions, protocol)
        np.testing.assert_array_equal(before[:5], after[:5])
        self.assertNotEqual(before[5], after[5])

    def test_holm_step_down_is_monotonic_in_sorted_order(self):
        self.assertEqual(holm({"a": 0.02, "b": 0.05, "c": 0.04}), {"a": 0.06, "c": 0.08, "b": 0.08})
