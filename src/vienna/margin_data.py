"""Read verified Binance minute wicks and settlement marks for margin replay."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .inventory import CDN, Series, validate_symbol
from .market import Archive, HOUR_MS, _archive
from .micro_data import utc_day_start
from .protocol import DAY_MS
from .research_data import MINUTE_MS, _settlement_marks, load_funding_schedule, month_start

MINUTE_SERIES = {"mark": Series("futures/um", "markPriceKlines", "1m"),
                 "trade": Series("futures/um", "klines", "1m")}


@dataclass(frozen=True)
class Settlement:
    time_ms: int
    rate: float
    mark: float


@dataclass(frozen=True)
class MinuteBars:
    first_ms: int
    prices: np.ndarray
    archive: Archive


def _bounds(period: str) -> tuple[int, int, str]:
    if len(period) == 10:
        start = utc_day_start(period)
        return start, start + DAY_MS, "daily"
    start = month_start(period)
    next_month = (datetime.fromtimestamp(start / 1000, timezone.utc).date() + timedelta(days=32)).replace(day=1)
    return start, utc_day_start(next_month.isoformat()), "monthly"


def minute_bars(symbol: str, kind: str, period: str, cache: Path) -> MinuteBars:
    validate_symbol(symbol)
    first, stop, cadence = _bounds(period)
    key = MINUTE_SERIES[kind].key(symbol, period).replace("/monthly/", f"/{cadence}/", 1)
    path = cache / key.removeprefix("data/")
    path.parent.mkdir(parents=True, exist_ok=True)
    content, archive = _archive(f"{CDN}/{key}", path)
    records = []
    with ZipFile(BytesIO(content)) as raw, TextIOWrapper(raw.open(f"{path.stem}.csv"), encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if not records and row and row[0] == "open_time":
                continue
            if len(row) != 12:
                raise ValueError(f"unexpected minute candle schema in {path.name}")
            opened = first + len(records) * MINUTE_MS
            if int(row[0]) != opened or int(row[6]) != opened + MINUTE_MS - 1:
                raise ValueError(f"missing, duplicated, or unclosed minute at {opened} in {path.name}")
            records.append(tuple(map(float, row[1:5])))
    if len(records) != (stop - first) // MINUTE_MS:
        raise ValueError(f"incomplete minute archive: {path.name}")
    prices = np.array(records, dtype=float)
    opened, high, low, closed = prices.T
    if (not np.isfinite(prices).all() or np.any(low <= 0) or np.any(low > np.minimum(opened, closed))
            or np.any(high < np.maximum(opened, closed))):
        raise ValueError(f"invalid minute OHLC prices: {path.name}")
    return MinuteBars(first, prices, archive)


def settlements(
    symbol: str, first: str, last: str, cache: Path, *, archived: bool,
) -> tuple[list[Settlement], tuple[Archive, ...]]:
    start = utc_day_start(first)
    stop = utc_day_start(last) + DAY_MS
    api, snapshot = _settlement_marks(symbol, start, stop, cache)
    sources = (snapshot,)
    if archived:
        stamps, rates, _, archives = load_funding_schedule(symbol, first[:7], last[:7], cache)
        sources += archives
        eligible = (stamps >= start) & (stamps < stop)
        expected = dict(zip(stamps[eligible].tolist(), rates[eligible].tolist(), strict=True))
        if set(api) != set(expected) or any(abs(api[t][0] - rate) > 1e-10 for t, rate in expected.items()):
            raise ValueError(f"funding API and verified archive disagree for {symbol}: {first} to {last}")
    times = sorted(api)
    bounds = [start, *times, stop]
    if any(b - a > 8 * HOUR_MS + MINUTE_MS for a, b in zip(bounds, bounds[1:])):
        raise ValueError(f"incomplete funding history for {symbol}: {first} to {last}")
    records = [Settlement(time, rate, mark) for time, (rate, mark) in sorted(api.items())]
    if any(not np.isfinite([row.rate, row.mark]).all() or row.mark <= 0 for row in records):
        raise ValueError(f"invalid funding rate or settlement mark for {symbol}")
    return records, sources


def days_between(first: str, last: str) -> list[str]:
    start, end = date.fromisoformat(first), date.fromisoformat(last)
    return [(start + timedelta(days=offset)).isoformat() for offset in range((end - start).days + 1)]
