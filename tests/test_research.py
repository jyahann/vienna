import unittest
from datetime import datetime, timedelta, timezone
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from vienna.backtest import cost_filtered_positions, simulate
from vienna.forecast import walk_forward
from vienna.market import _read_month, inclusive_months


class WalkForwardTests(unittest.TestCase):
    def test_future_changes_do_not_change_earlier_forecasts(self):
        rng = np.random.default_rng(17)
        values = rng.normal(0, 0.01, 45)
        revised = values.copy()
        now = 21
        revised[now:] *= -3
        config = dict(lags=4, initial_hours=10, refit_hours=5, alpha=1)
        original = walk_forward(values, **config)
        changed = walk_forward(revised, **config)

        evaluated_through_now = now + 1 - config["initial_hours"]
        np.testing.assert_array_equal(
            original.ridge[:evaluated_through_now], changed.ridge[:evaluated_through_now]
        )
        self.assertNotEqual(
            original.ridge[evaluated_through_now], changed.ridge[evaluated_through_now]
        )
        np.testing.assert_array_equal(original.persistence, values[9:-1])
        self.assertEqual(original.refits, 7)


class BacktestTests(unittest.TestCase):
    def test_flat_payoff_and_fees_on_both_sides(self):
        returns = np.array([0.02, -0.01, 0.30])
        signals = np.array([1, -1, 0])
        result = simulate(returns, signals, cost_bps=10)
        expected = [0.02 - 0.001 * 2.02, 0.01 - 0.001 * 1.99, 0]
        np.testing.assert_allclose(result.net_returns, expected)
        np.testing.assert_allclose(result.equity, np.cumprod(1 + np.array(expected)))

    def test_filter_uses_side_specific_breakeven(self):
        positions = cost_filtered_positions(np.array([0.002, -0.002, 0.003, -0.001]), 10)
        np.testing.assert_array_equal(positions, [0, -1, 1, 0])


class MarketTests(unittest.TestCase):
    def test_month_range_includes_both_ends(self):
        self.assertEqual(inclusive_months("2025-12", "2026-02"), ["2025-12", "2026-01", "2026-02"])

    def test_duplicate_hour_with_complete_row_count_is_rejected(self):
        name = "TEST-1h-2025-02"
        start = datetime(2025, 2, 1, tzinfo=timezone.utc)
        timestamps = [
            int((start + timedelta(hours=hour)).timestamp() * 1000)
            for hour in range(28 * 24)
        ]
        timestamps[1] = timestamps[0]
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr(
                f"{name}.csv",
                "\n".join(f"{stamp},100,102,98,101,0,0,0,0,0,0,0" for stamp in timestamps),
            )
        with self.assertRaisesRegex(ValueError, "duplicated"):
            _read_month(buffer.getvalue(), name, "2025-02")


if __name__ == "__main__":
    unittest.main()
