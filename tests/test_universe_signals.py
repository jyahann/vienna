import unittest

from vienna.protocol import DAY_MS
from vienna.universe_data import Notice, epoch
from vienna.universe_signals import CrossSectionProtocol, Observations, candidate


class UniverseSignalTests(unittest.TestCase):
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
