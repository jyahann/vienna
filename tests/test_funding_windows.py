import unittest

import numpy as np

from vienna.funding_windows import interest_metrics, quote_asof, trade_metrics
from vienna.micro_data import Quotes, Trades


class FundingWindowTests(unittest.TestCase):
    def test_quotes_use_arrival_time_and_discard_stale_or_invalid_updates(self):
        tape = Quotes(
            np.array([1_000_001, 2_000_000, 3_000_000]), np.array([900_000, 1_900_000, 2_900_000]),
            np.array([100, 101, np.nan]), np.array([102, 103, np.nan]),
        )
        bid, ask, feed = quote_asof(tape, np.array([1000, 1001, 2000, 3000, 14000]))
        np.testing.assert_array_equal(bid, [np.nan, 100, 101, np.nan, np.nan])
        np.testing.assert_array_equal(ask, [np.nan, 102, 103, np.nan, np.nan])
        self.assertAlmostEqual(feed[1], 100.001)

    def test_first_minute_flow_uses_aggressor_and_excludes_next_minute(self):
        trades = Trades(
            np.array([999, 1000, 1500, 61000]), np.array([99, 100, 101, 102]),
            np.array([100, 200, 100, 900]), np.array([1, 1, -1, 1]),
        )
        result = trade_metrics(trades, 1000)
        self.assertEqual(result["first_minute_notional"], 300.0)
        self.assertAlmostEqual(result["first_minute_imbalance"], 1 / 3)
        self.assertIsNone(result["trade_abs_move_bps_1s"])
        self.assertAlmostEqual(result["trade_move_bps_60s"], 200)

    def test_interest_uses_observations_on_both_sides_of_anchor(self):
        time = 15 * 60_000
        rows = [{"observation_ms": timestamp, "open_interest_quantity": quantity} for timestamp, quantity in (
            (time - 5 * 60_000, 100), (time, 99), (time + 5 * 60_000, 101),
        )]
        self.assertAlmostEqual(interest_metrics(rows, time)["oi_change_pct"], 1.0)
