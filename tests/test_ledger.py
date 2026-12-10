import unittest

import numpy as np

from vienna.execution import SCENARIOS, execute_perp
from vienna.ledger import DeferredFills, ExecutionCost, simulate_ledger
from vienna.market import Candles
from vienna.research_data import MINUTE_MS, Funding


class LedgerTests(unittest.TestCase):
    def test_funding_uses_held_side_at_reversal_and_exit(self):
        times = np.array([0, 10, 20, 30, 40])
        prices = np.full((5, 1), 100.0)
        targets = np.array([[0.5], [0.5], [-0.5], [0.0]])
        funding = Funding(
            np.array([0, 20, 30, 40]), np.full(4, 0.01), np.full(4, 8),
            np.full(4, 100.0), np.ones(4, dtype=bool), (),
        )
        ledger = simulate_ledger(times, prices, targets, (ExecutionCost(5, 2, 1),), funding)
        self.assertEqual(ledger.funding_pnl[0], 0)
        self.assertLess(ledger.funding_pnl[2], 0)
        self.assertGreater(ledger.funding_pnl[3], 0)
        self.assertEqual(ledger.funding_pnl[4], 0)
        self.assertTrue(np.all(ledger.traded_notional[[0, 2, 3]] > 0))
        self.assertEqual(ledger.quantity[-1, 0], 0)
        np.testing.assert_allclose(
            np.diff(np.r_[1.0, ledger.equity]),
            ledger.price_pnl + ledger.funding_pnl - ledger.commission - ledger.spread - ledger.slippage,
            atol=1e-14,
        )

    def test_fixed_long_holds_quantity_and_pays_at_terminal_fill(self):
        ledger = simulate_ledger(
            np.arange(3), np.array([[100], [110], [120]]), np.ones((2, 1)),
            (ExecutionCost(10),),
        )
        np.testing.assert_allclose(ledger.quantity[0], ledger.quantity[1])
        self.assertGreater(ledger.commission[-1], 0)
        self.assertEqual(ledger.quantity[-1, 0], 0)
        self.assertAlmostEqual(ledger.equity[-1], 120 / 100 * (1 - 0.001) / (1 + 0.001))

    def test_delayed_entry_uses_next_minute_and_books_intervening_funding(self):
        decisions = np.array([0, 60, 120]) * MINUTE_MS
        opens = np.full(3, 100.0)
        hourly = Candles(decisions, opens, opens, ())
        minute_opens = np.array([100.0, 110.0, 120.0])
        minute = Candles(decisions + MINUTE_MS, minute_opens, minute_opens, ())
        funding = Funding(
            decisions[1:2] + 1, np.array([0.01]), np.array([8]),
            np.array([100.0]), np.array([True]), (),
        )
        weights = np.array([1.0, 0.0])
        boundary, delayed = [
            execute_perp(decisions, weights, hourly, minute, funding, scenario)
            for scenario in SCENARIOS[:2]
        ]
        self.assertEqual(boundary.funding_pnl.sum(), 0)
        self.assertLess(delayed.funding_pnl[1], 0)
        self.assertGreater(delayed.price_pnl[1], 0)

    def test_later_spot_price_changes_cash_without_changing_order_size(self):
        time = np.array([0, 10])
        quotes = np.array([[100, 100], [105, 105]])
        costs = (ExecutionCost(0), ExecutionCost(0))
        weights = np.array([[-0.4, 0.4]])
        delay = DeferredFills(np.array([[0, 1], [10, 11]]), np.array([[100, 102], [105, 101]]))
        direct = simulate_ledger(time, quotes, weights, costs)
        later = simulate_ledger(time, quotes, weights, costs, deferred=delay)
        np.testing.assert_array_equal(direct.quantity, later.quantity)
        np.testing.assert_allclose(later.timing_cost, [0.008, 0.016])
        self.assertAlmostEqual(later.equity[-1], 0.976)
