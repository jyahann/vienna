import unittest

import numpy as np

from vienna.margin_data import Settlement
from vienna.margin_replay import MODES, Position, allocate_funding, maintenance, replay
from vienna.research_data import MINUTE_MS


class MarginReplayTests(unittest.TestCase):
    def test_mark_wick_crosses_while_trade_and_mark_closes_survive(self):
        marks = np.array([[100., 100., 100., 100.], [100., 101., 95., 101.], [101., 101., 101., 101.]])
        trades = marks.copy()
        trades[1, 2] = 99.
        position = Position(1, 20, 0., 0.005, 100.)
        outcome = replay(0, marks, trades, [], position, MODES[0])
        self.assertEqual(outcome.breach.minute_ms, MINUTE_MS)
        self.assertIsNone(outcome.breach.exact_ms)
        self.assertEqual(outcome.pnl_usdt, -1010.)
        self.assertIs(type(outcome.terminal_without_liquidation_usdt), float)
        self.assertGreater(outcome.terminal_without_liquidation_usdt, 0.)
        for control in (MODES[2], MODES[3]):
            self.assertIsNone(replay(0, marks, trades, [], position, control).breach)

    def test_funding_timing_and_free_cash_change_mark_wick_trigger(self):
        marks = np.array([[100., 100., 100., 100.], [100., 100., 95.5, 97.], [97., 97., 97., 97.]])
        event = Settlement(MINUTE_MS + 1, 0.0006, 96.)
        position = Position(1, 20, 0., 0.005, 100.)
        first = replay(0, marks, marks, [event], position, MODES[0])
        last = replay(0, marks, marks, [event], position, MODES[1])
        reserved = replay(0, marks, marks, [event], Position(1, 20, 250., 0.005, 100.), MODES[0])
        self.assertEqual(first.breach.phase, "extreme after funding (scenario)")
        self.assertIsNone(first.breach.exact_ms)
        self.assertIsNone(last.breach)
        self.assertIsNone(reserved.breach)
        self.assertEqual(reserved.final_isolated_usdt, 1_000.)
        self.assertAlmostEqual(reserved.funding[0].paid_to_wallet_usdt, -11.52)
        self.assertAlmostEqual(reserved.final_free_usdt, 238.48)

    def test_short_margin_uses_high_and_rising_maintenance_requirement(self):
        marks = np.array([[100., 100., 100., 100.], [100., 105., 99., 100.], [100., 100., 100., 100.]])
        position = Position(-1, 20, 0., 0.005, 100.)
        outcome = replay(0, marks, marks, [], position, MODES[0])
        self.assertEqual(outcome.breach.reference_price, 105.)
        self.assertAlmostEqual(outcome.breach.margin_buffer_usdt, -105.)
        self.assertEqual(maintenance(25_000, 0.005), 125.)
        self.assertEqual(maintenance(30_000, 0.005), 175.)
        self.assertEqual(allocate_funding(2., 1000., -5.), (0., 997.))
        self.assertEqual(allocate_funding(0., 997., 5.), (5., 997.))
