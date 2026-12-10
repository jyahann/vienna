import contextlib
import io
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vienna.prospective import main
from vienna.prospective_protocol import PROSPECTIVE, calendar_status, pinned_history
from vienna.prospective_study import _decision, interval_returns


class ProspectiveTests(unittest.TestCase):
    def test_window_and_archive_gate_follow_utc(self):
        self.assertEqual(PROSPECTIVE.days, 90)
        zone = timezone(timedelta(hours=5))
        for as_of, expected in (
            (datetime(2027, 1, 1, 4, 59, tzinfo=zone), "awaiting_window_start"),
            (datetime(2027, 1, 1, 5, tzinfo=zone), "window_in_progress"),
            (datetime(2027, 4, 1, 5, tzinfo=zone), "awaiting_monthly_archives"),
            (datetime(2027, 4, 5, 5, tzinfo=zone), "calendar_ready_archive_verification_required"),
        ):
            self.assertEqual(calendar_status(as_of)["status"], expected)

    def test_early_run_does_not_read_market_data_or_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not-created" / "run"
            with (patch("vienna.prospective.datetime") as clock, patch("vienna.prospective.evaluate") as study,
                  contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as raised):
                clock.now.return_value = datetime(2027, 2, 1, tzinfo=timezone.utc)
                main(["run", "--output", str(path)])
            study.assert_not_called()
            self.assertFalse(path.parent.exists())
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("window_in_progress", errors.getvalue())

    def test_primary_decision_requires_coverage_and_absolute_carry_profit(self):
        pooled = {"paired_days": 90, "bootstrap": {"7": {"ci95": [0.1, 0.2]}}, "holm_p": 0.02, "positive_fold_fraction": 0.7}
        self.assertEqual(_decision(pooled, 90)["status"], "passed")
        self.assertEqual(_decision(pooled, 90, -0.01)["status"], "did_not_pass")
        self.assertEqual(_decision(pooled | {"paired_days": 89}, 90)["status"], "inconclusive_incomplete_pairs")

    def test_daily_returns_reconcile_from_initial_capital_to_terminal_equity(self):
        ledger = SimpleNamespace(equity=np.array([0.99, 1.02, 1.01]))
        returns = interval_returns(ledger)
        self.assertAlmostEqual(returns[0], 0.02)
        self.assertAlmostEqual(np.prod(1 + returns), ledger.equity[-1])

    def test_pinned_training_archives_are_available_as_package_data(self):
        self.assertEqual(len(pinned_history()), 213)
