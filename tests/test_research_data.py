import unittest
from datetime import datetime, timezone
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from vienna.market import HOUR_MS, _read_month
from vienna.research_data import Funding


class ResearchDataTests(unittest.TestCase):
    def test_funding_features_use_only_earlier_settlements(self):
        funding = Funding(
            np.array([10, 20]), np.array([0.001, -0.002]), np.array([8, 8]),
            np.array([100, 101]), np.array([True, False]), (),
        )
        rate, age = funding.features(np.array([9, 10, 11, 20, 21]))
        np.testing.assert_array_equal(rate, [np.nan, np.nan, 0.001, 0.001, -0.002])
        np.testing.assert_allclose(age * HOUR_MS, [np.nan, np.nan, 1, 10, 1])

    def test_microsecond_candles_require_consistent_close_units(self):
        month = "2025-02"
        start = int(datetime(2025, 2, 1, tzinfo=timezone.utc).timestamp() * 1000)
        name = "TEST-1h-2025-02"
        stamps = start + HOUR_MS * np.arange(28 * 24)

        def archived(close_scale):
            rows = [
                f"{stamp * 1000},100,102,98,101,0,{(stamp + HOUR_MS) * close_scale - 1},0,0,0,0,0"
                for stamp in stamps
            ]
            content = BytesIO()
            with ZipFile(content, "w") as bundle:
                bundle.writestr(f"{name}.csv", "\n".join(rows))
            return content.getvalue()

        actual, _, _ = _read_month(archived(1000), name, month, verify_close=True)
        np.testing.assert_array_equal(actual, stamps)
        with self.assertRaisesRegex(ValueError, "closing timestamps"):
            _read_month(archived(1), name, month, verify_close=True)

    def test_research_grid_preserves_holes_and_excludes_unclosed_prices(self):
        stamp = int(datetime(2025, 2, 1, tzinfo=timezone.utc).timestamp() * 1000)
        name = "TEST-1h-2025-02"
        content = BytesIO()
        with ZipFile(content, "w") as bundle:
            bundle.writestr(f"{name}.csv", (
                f"{stamp},100,102,98,101,0,{stamp + HOUR_MS - 1},0,0,0,0,0\n"
                f"{stamp + HOUR_MS * 2},100,102,98,103,0,{stamp + HOUR_MS * 2 + 10},0,0,0,0,0\n"
            ))
        time, _, close = _read_month(content.getvalue(), name, "2025-02", verify_close=True, allow_missing=True)
        self.assertEqual(len(time), 28 * 24)
        np.testing.assert_array_equal(close[:4], [101, np.nan, np.nan, np.nan])
