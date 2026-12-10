import unittest
from datetime import date, timedelta

from vienna.dated_backtest import DatedProtocol, signals, simulate_dated
from vienna.dated_data import Contract, DatedMarket, cl_expiry, vx_nominal_expiry


class DatedFuturesTests(unittest.TestCase):
    def fixture(self):
        dates = [date(2020, 1, 2) + timedelta(days=i) for i in (0, 1, 4, 5, 6, 7)]
        contracts = {
            key: Contract(key, str(expiry)[:7], expiry, "test") for key, expiry in (
                ("A", date(2020, 1, 14)), ("B", date(2020, 2, 14)), ("C", date(2020, 3, 14)),
            )
        }
        market = DatedMarket("test", "test", "UTC", "15:00", 1, 1, 1, contracts,
                             {date: {"A": 10, "B": 30, "C": 35} for date in dates}, ())
        protocol = DatedProtocol(initial_equity=1000, trend_sessions=1, commission_per_side=0)
        return market, dates, protocol

    def test_post_roll_pnl_uses_same_contract_and_books_both_sides(self):
        market, dates, protocol = self.fixture()
        plans = signals(market, dates[2], dates[-1], protocol)
        ledger, fills = simulate_dated(market, plans, "long_front", protocol, 0)
        self.assertEqual([row["variation_margin"] for row in ledger], [0, 0, 0, 0])
        self.assertEqual(ledger[-1]["equity"], 1000)
        roll = [row for row in fills if row["reason"] == "roll"]
        self.assertEqual([(row["contract"], row["quantity_change"]) for row in roll], [("A", -50), ("B", 16)])

    def test_negative_price_is_a_valid_mark_and_cannot_change_same_day_signal(self):
        market, dates, protocol = self.fixture()
        original = signals(market, dates[2], dates[-1], protocol)
        market.settlement[dates[2]]["A"] = -5
        modified = signals(market, dates[2], dates[-1], protocol)
        self.assertEqual(original[0], modified[0])
        self.assertNotEqual(original[1].trend_points, modified[1].trend_points)
        ledger, _ = simulate_dated(market, modified, "long_front", protocol, 0)
        self.assertEqual(ledger[0]["positions"], {"A": 50})
        self.assertEqual(ledger[1]["variation_margin"], 750)

    def test_contract_month_rules(self):
        self.assertEqual(cl_expiry(date(2020, 5, 1)), date(2020, 4, 21))
        self.assertEqual(cl_expiry(date(2017, 12, 1)), date(2017, 11, 20))
        self.assertEqual(cl_expiry(date(2024, 7, 1)), date(2024, 6, 20))
        self.assertEqual(vx_nominal_expiry(date(2026, 11, 1)), date(2026, 11, 18))
