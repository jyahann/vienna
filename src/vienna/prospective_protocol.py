"""Preregistered dates, inputs and decision rules for the independent window."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from importlib.resources import files

from .inventory import CDN, SERIES
from .protocol import Protocol

REGISTERED_ON = date(2026, 12, 10)
SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
HISTORY_END = "2026-11"
HISTORY_SHA256 = "9b8fa506508be625f9ae079d4a5d815bc20a18054cd7d0ba8caa4c38521c3dae"
PROTOCOL = Protocol(train_start="2021-01", volatility_days=(1, 7), refit_hours=168, min_train_hours=720,
                    ridge_alpha=25.0, carry_gross_weight=0.98, seed=20261210, bootstrap_draws=2000, bootstrap_days=(7, 14))
PRIMARY = "preregistered_primary"
HAR_TEST = "har_vs_past_rv_1d"
CARRY_TEST = "positive_funding_vs_always_hedged"
CARRY_SCENARIO = "minute_delay"
ALPHA = 0.05
MIN_POSITIVE_WEEK_FRACTION = 0.5


@dataclass(frozen=True)
class Window:
    start: date
    stop: date

    @property
    def first_month(self) -> str:
        return self.start.strftime("%Y-%m")

    @property
    def last_month(self) -> str:
        return (self.stop - timedelta(days=1)).strftime("%Y-%m")

    @property
    def funding_warmup_month(self) -> str:
        return (self.start - timedelta(days=1)).strftime("%Y-%m")

    @property
    def earliest_monthly_release(self) -> date:
        return self.stop + timedelta(days=(-self.stop.weekday()) % 7)

    @property
    def days(self) -> int:
        return (self.stop - self.start).days


PROSPECTIVE = Window(date(2027, 1, 1), date(2027, 4, 1))
REHEARSAL = Window(date(2026, 11, 1), date(2026, 12, 1))


def calendar_status(as_of: datetime, window: Window = PROSPECTIVE) -> dict:
    if as_of.tzinfo is None:
        raise ValueError("the calendar check requires a timezone-aware timestamp")
    today = as_of.astimezone(timezone.utc).date()
    if today < window.start:
        status = "awaiting_window_start"
    elif today < window.stop:
        status = "window_in_progress"
    elif today < window.earliest_monthly_release:
        status = "awaiting_monthly_archives"
    else:
        status = "calendar_ready_archive_verification_required"
    return {
        "status": status, "registered_on_utc": REGISTERED_ON.isoformat(), "as_of_utc": as_of.astimezone(timezone.utc).isoformat(),
        "start_utc_inclusive": window.start.isoformat(), "stop_utc_exclusive": window.stop.isoformat(),
        "earliest_expected_archive_date_utc": window.earliest_monthly_release.isoformat(), "scheduled_days": window.days,
        "pinned_history_sha256": HISTORY_SHA256,
    }


def pinned_history() -> dict[str, str]:
    content = files("vienna").joinpath("prospective-history.json").read_bytes()
    if hashlib.sha256(content).hexdigest() != HISTORY_SHA256:
        raise ValueError("the preregistered training archive manifest has changed")
    return {f"{CDN}/{SERIES['perp_hour'].key(symbol, month)}": digest
            for symbol, months in json.loads(content).items() for month, digest in months.items()}
