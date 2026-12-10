import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vienna.bybit_data import _funding_rows, _kline_page
from vienna.market import Archive


class BybitDataTests(unittest.TestCase):
    @patch("vienna.bybit_data._request")
    def test_funding_pages_move_back_by_one_millisecond_and_sort_once(self, request):
        def event(t):
            return {"symbol": "BTCUSDT", "fundingRateTimestamp": str(t), "fundingRate": "0.0001"}

        source = Archive("test", "hash")
        request.side_effect = [
            ({"category": "linear", "list": [event(t) for t in range(400, 200, -1)]}, 500, source),
            ({"category": "linear", "list": [event(200), event(100)]}, 500, source),
        ]
        times, rates, provenance = _funding_rows("BTCUSDT", 100, 401, Path("unused"))
        self.assertEqual(request.call_args_list[1].kwargs["endTime"], 200)
        np.testing.assert_array_equal(times, np.r_[100, np.arange(200, 401)])
        self.assertTrue(np.all(rates == 0.0001))
        self.assertEqual(len(provenance), 2)

    @patch("vienna.bybit_data._request")
    def test_incomplete_or_unclosed_kline_page_is_rejected(self, request):
        response = {"category": "spot", "symbol": "BTCUSDT", "list": [["0", "100", "110", "90", "101", "5", "500"]]}
        source = Archive("test", "hash")
        request.return_value = response, 119_999, source
        with self.assertRaisesRegex(ValueError, "missing, duplicate or unclosed"):
            _kline_page("kline", "BTCUSDT", "spot", 0, 2, 1, Path("unused"))
        request.return_value = response, 60_000, source
        candles = _kline_page("kline", "BTCUSDT", "spot", 0, 1, 1, Path("unused"))
        np.testing.assert_array_equal(candles.open_price, [100])
