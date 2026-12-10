import unittest

from vienna.protocol import DAY_MS
from vienna.universe_data import Notice, epoch
from vienna.universe_execution import components, order_path
from vienna.universe_signals import CrossSectionProtocol, Observations, candidate
from vienna.universe_study import _attribution


class UniverseSignalTests(unittest.TestCase):
    def test_symbol_attribution_preserves_missing_week_status(self):
        keys = {"strategy": "combined", "cost_bps": 6}
        weeks = [keys | {"entry_utc": "first", "net_return": 0.2},
                 keys | {"entry_utc": "second", "net_return": -0.1}]
        contributions = {("combined", 6, "TESTUSDT"): {"first": 0.05, "second": -0.03}}
        row, = _attribution(weeks, contributions)
        self.assertAlmostEqual(row["sum_of_weekly_net_contributions"], 0.02)
        self.assertAlmostEqual(row["compounded_portfolio_return_excluding_contribution"], 1.15 * 0.93 - 1)
        weeks[1]["net_return"] = None
        row, = _attribution(weeks, contributions)
        self.assertIsNone(row["compounded_portfolio_return_excluding_contribution"])

    def test_delisting_after_entry_closes_only_on_a_later_tradable_boundary(self):
        entry, exit_at = epoch("2026-10-19"), epoch("2026-10-26")
        seen = epoch("2026-10-21 09:30")
        documentation = Notice("TESTUSDT", seen, seen, seen, epoch("2026-10-23 09:00"), "test")
        self.assertEqual(order_path(documentation, entry, exit_at).exit_ms, epoch("2026-10-22"))
        self.assertEqual(order_path(documentation, epoch("2026-10-22"), exit_at).status, "cancelled after notice")
        same_day = Notice("TESTUSDT", seen, seen, seen, epoch("2026-10-21 12:00"), "test")
        self.assertEqual(order_path(same_day, entry, exit_at).status, "unpriced automatic settlement")

    def test_unpriced_legs_never_become_cash_returns(self):
        self.assertIsNone(components({"status": "unpriced fill"}, 0.25, 6))
        priced = {"status": "completed", "entry_price": 10, "exit_price": 11, "price_per_unit": 1, "funding_per_unit": -0.1}
        long = components(priced, 0.5, 6)
        short = components(priced, -0.5, 6)
        self.assertAlmostEqual(long["price"], -short["price"])
        self.assertAlmostEqual(long["funding"], -short["funding"])
        self.assertAlmostEqual(long["cost"], short["cost"])

    def test_selection_does_not_see_future_bars_funding_or_announcements(self):
        decision = epoch("2026-10-04")
        entry, end = decision + DAY_MS, decision + 8 * DAY_MS
        notice = Notice("TESTUSDT", decision + 1, decision + 1, entry, entry + DAY_MS, "test")
        trade = {d: [d, 100, 105, 9_000_000, True] for d in range(decision - 22 * DAY_MS, decision, DAY_MS)}
        index = {d: [d, 100, 100, 0, True] for d in trade}
        settled = [[d, 8, 0.0001] for d in range(decision - 3 * DAY_MS, decision, DAY_MS // 3)]
        protocol = CrossSectionProtocol()
        original = candidate(Observations(trade, index, settled), notice, decision, entry, end, protocol)
        self.assertEqual(original[1], "eligible")
        trade[decision] = [decision, 10000, 20000, 1e20, True]
        index[decision] = [decision, 1, 1, 0, True]
        settled += [[decision, 8, 10]]
        self.assertEqual(candidate(Observations(trade, index, settled), notice, decision, entry, end, protocol), original)
        self.assertEqual(candidate(Observations(trade, index, settled), notice, decision + 1, entry, end, protocol)[1],
                         "known delisting")
