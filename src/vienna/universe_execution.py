"""Price weekly perp trades without inventing fills around delistings."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .market import HOUR_MS
from .protocol import DAY_MS
from .research_data import _settlement_marks, load_series
from .universe_data import Notice
from .universe_signals import Observations, blocked, utc


@dataclass(frozen=True)
class ExitPlan:
    status: str
    exit_ms: int | None


def order_path(notice: Notice | None, entry: int, exit_at: int) -> ExitPlan:
    if blocked(notice, entry, entry, exit_at):
        return ExitPlan("cancelled after notice", None)
    if notice and entry < notice.known_ms <= exit_at and notice.settlement_ms <= exit_at:
        close = (notice.known_ms // DAY_MS + 1) * DAY_MS
        if close >= notice.settlement_ms or close > exit_at:
            return ExitPlan("unpriced automatic settlement", None)
        return ExitPlan("closed early after notice", close)
    return ExitPlan("completed", exit_at)


class PaymentMarks:
    def __init__(self, cache: Path, start: int, stop: int):
        self.cache = cache
        self.start = start
        self.stop = stop
        self.direct: dict = {}
        self.hourly: dict = {}
        self.provenance: dict = {}

    def price(self, symbol: str, stamp: int, rate: float) -> tuple[float, str]:
        if symbol not in self.direct:
            try:
                marks, archive = _settlement_marks(symbol, self.start, self.stop, self.cache)
                details = {"funding_api": asdict(archive)}
            except (OSError, ValueError, KeyError) as error:
                marks = {}
                details = {"funding_api_error": str(error)}
            self.direct[symbol] = marks
            self.provenance[symbol] = details | {"hourly_mark_archives": {}}
        direct = self.direct[symbol].get(stamp)
        if direct and np.isclose(direct[0], rate, rtol=0, atol=1e-10) and np.isfinite(direct[1]) and direct[1] > 0:
            return direct[1], "observed settlement mark"
        month = utc(stamp)[:7]
        key = (symbol, month)
        if key not in self.hourly:
            prices = load_series(symbol, "mark_hour", month, month, self.cache)
            self.hourly[key] = prices
            self.provenance[symbol]["hourly_mark_archives"][month] = [asdict(item) for item in prices.archives]
        prices = self.hourly[key]
        index = int(np.searchsorted(prices.open_time_ms, stamp, side="right")) - 1
        if index < 0 or not np.isfinite(prices.open_price[index]) or stamp - prices.open_time_ms[index] >= HOUR_MS:
            raise ValueError(f"{symbol}: hourly mark unavailable at {utc(stamp)}")
        return float(prices.open_price[index]), "hourly mark proxy"


def _observed_funding(rows: list[list], entry: int, exit_at: int) -> list[list]:
    stamps = [row[0] for row in rows]
    left = bisect_right(stamps, entry)
    right = bisect_right(stamps, exit_at)
    if not left or right <= left:
        raise ValueError("missing settlement coverage for executed period")
    current = rows[left - 1:right]
    if any(b[0] - a[0] > max(a[1], b[1]) * HOUR_MS + 60_000 or b[0] <= a[0]
           for a, b in zip(current, current[1:])) or exit_at - current[-1][0] > current[-1][1] * HOUR_MS + 60_000:
        raise ValueError("gap in actual funding events for executed period")
    return current[1:]


def price_leg(
    symbol: str, series: Observations, notice: Notice | None, entry: int, exit_at: int, marks: PaymentMarks,
) -> dict:
    path = order_path(notice, entry, exit_at)
    if path.exit_ms is None:
        return {"status": path.status, "exit_ms": None}
    first, last = series.trade.get(entry), series.trade.get(path.exit_ms)
    if not first or not last or first[3] <= 0 or last[3] <= 0:
        return {"status": "unpriced fill", "exit_ms": path.exit_ms}
    # The quantity is valued against the genuine entry price. Funding at a
    # coincident exit is charged to the position held immediately before it.
    payments = []
    try:
        for stamp, _, rate in _observed_funding(series.funding, entry, path.exit_ms):
            mark, source = marks.price(symbol, stamp, rate)
            payments.append({"time_ms": stamp, "rate": rate, "mark": mark, "source": source})
    except (OSError, ValueError, KeyError) as error:
        return {"status": "unpriced funding", "exit_ms": path.exit_ms, "detail": str(error)}
    return {
        "status": path.status, "exit_ms": path.exit_ms, "entry_price": first[1], "exit_price": last[1],
        "payments": payments,
        "price_per_unit": last[1] - first[1],
        "funding_per_unit": -sum(event["rate"] * event["mark"] for event in payments),
    }


def components(priced: dict, weight: float, cost_bps: int) -> dict | None:
    if priced["status"].startswith("cancelled"):
        return {"price": 0.0, "funding": 0.0, "cost": 0.0, "turnover": 0.0}
    if "entry_price" not in priced:
        return None
    quantity = weight / priced["entry_price"]
    turnover = abs(quantity) * (priced["entry_price"] + priced["exit_price"])
    return {
        "price": quantity * priced["price_per_unit"], "funding": quantity * priced["funding_per_unit"],
        "cost": cost_bps / 10_000 * turnover, "turnover": turnover,
    }
