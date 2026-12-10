import unittest

import numpy as np

from vienna.ledger import ExecutionCost, simulate_ledger
from vienna.research_data import Funding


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
