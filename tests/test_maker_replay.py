import unittest

from vienna.maker_data import LATENCY, SECOND, WAIT, Book, Trade
from vienna.maker_replay import as_of, passive_fills, replay, sweep


class MakerReplayTests(unittest.TestCase):
    def test_queue_changes_follow_trade_clock_without_double_counting(self):
        start = SECOND
        books = [Book(start + 20, start + 10, ((99.0, 1.0),), ((101.0, 1.0),))]
        trades = [Trade(start + 11, start + 10, "sell", 99.0, 1.0, 1),
                  Trade(start + 21, start + 15, "sell", 99.0, 2.0, 2),
                  Trade(start + 25, start - 1, "sell", 99.0, 10.0, 3),
                  Trade(start + 26, start + 26, "buy", 99.0, 10.0, 4),
                  Trade(start + 100, start + 100, "sell", 99.0, 10.0, 5)]
        options = books, trades, "buy", 99.0, 2.0, 3.0, start, start + 100
        self.assertEqual(passive_fills(*options, use_depth=False), [])
        self.assertEqual([(fill.trade_id, fill.amount) for fill in passive_fills(*options, use_depth=True)], [(2, 1.0)])

    def test_missing_depth_beyond_visible_levels_does_not_advance_queue(self):
        books = [Book(11, 10, ((100.0, 2.0),), ((101.0, 2.0),))]
        trades = [Trade(21, 20, "sell", 99.0, 2.0, 1)]
        self.assertEqual(passive_fills(books, trades, "buy", 99.0, 1.0, 2.0, 0, 30, use_depth=True), [])

    def test_sweep_requires_visible_capacity_and_does_not_read_future_book(self):
        first = Book(10, 9, ((99.0, 2.0),), ((101.0, 1.0), (102.0, 2.0)))
        future = Book(12, 11, ((98.0, 2.0),), ((99.0, 1.0),))
        self.assertEqual(as_of([first, future], [10, 12], 11), first)
        self.assertEqual(sweep(first, "buy", 2.0), 203.0)
        self.assertIsNone(sweep(first, "buy", 4.0))

    def test_maker_accounts_for_partial_fill_expiry_sweep_and_fees(self):
        decision = 10 * SECOND
        start = decision + LATENCY
        stop = start + WAIT
        books = [Book(t, t, ((99.0, 1.0),), ((101.0, 3.0),)) for t in (decision, start, stop)]
        trades = [Trade(start + 100, start + 90, "sell", 99.0, 1.5, 12)]
        rows, ledger = replay(books, trades, decision, "buy", 1.0)
        self.assertAlmostEqual(rows[1]["maker_qty"], 0.5)
        self.assertAlmostEqual(rows[1]["taker_notional"], 50.5)
        self.assertAlmostEqual(rows[1]["cost_bps"], 3.515)
        self.assertAlmostEqual(rows[1]["price_cost_bps"], 0.0)
        self.assertAlmostEqual(rows[1]["fee_cost_bps"], 3.515)
        self.assertAlmostEqual(rows[0]["cost_bps"], 105.05)
        self.assertEqual(len(ledger), 2)
        self.assertTrue(all(row["trade_id"] == 12 for row in ledger))
