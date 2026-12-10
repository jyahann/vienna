"""Load verified research series and align prices and funding to UTC decisions."""

from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO, TextIOWrapper
from pathlib import Path
from urllib.parse import urlencode
from zipfile import BadZipFile, ZipFile

import numpy as np

from .inventory import CDN, SERIES, validate_symbol
from .market import Archive, Candles, HOUR_MS, _archive, _download, _read_month, _write_atomic, inclusive_months

MINUTE_MS = 60_000
FUNDING_API = "https://fapi.binance.com/fapi/v1/fundingRate"


def month_start(month: str) -> int:
    return int(datetime.strptime(month, "%Y-%m").replace(tzinfo=timezone.utc).timestamp() * 1000)


@dataclass(frozen=True)
class Funding:
    time_ms: np.ndarray
    rate: np.ndarray
    interval_hours: np.ndarray
    mark: np.ndarray
    mark_observed: np.ndarray
    archives: tuple[Archive, ...]
    api_snapshot: Archive | None = None
    api_error: str | None = None
    proxy_age_ms: np.ndarray | None = None

    def features(self, decision_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        previous = np.searchsorted(self.time_ms, decision_ms, side="left") - 1
        rate = np.full(len(decision_ms), np.nan)
        age = np.full(len(decision_ms), np.nan)
        known = previous >= 0
        rate[known] = self.rate[previous[known]]
        age[known] = (decision_ms[known] - self.time_ms[previous[known]]) / HOUR_MS
        return rate, age

    def coverage(self) -> dict:
        intervals, counts = np.unique(self.interval_hours, return_counts=True)
        observed_gaps = np.diff(self.time_ms) / HOUR_MS
        irregular = np.abs(observed_gaps - self.interval_hours[1:]) > 1 / 60
        return {
            "events": len(self.time_ms),
            "interval_counts": dict(zip(map(str, intervals), map(int, counts), strict=True)),
            "observed_settlement_marks": int(self.mark_observed.sum()),
            "proxy_marks": int((~self.mark_observed).sum()),
            "proxy": "latest mark candle open at or before settlement",
            "proxy_older_than_one_hour": (
                int(np.sum((~self.mark_observed) & (self.proxy_age_ms >= HOUR_MS)))
                if self.proxy_age_ms is not None else None
            ),
            "first_ms": int(self.time_ms[0]),
            "last_ms": int(self.time_ms[-1]),
            "irregular_intervals_ms": self.time_ms[1:][irregular].tolist(),
            "api_error": self.api_error,
        }


def inventory_hashes(path: Path) -> dict[str, str | None]:
    rows = json.loads(path.read_text())["archives"]
    return {row["url"]: row["sha256"] for row in rows}


def _load_archive(symbol: str, series: str, month: str, cache: Path, hashes: dict | None):
    key = SERIES[series].key(symbol, month)
    url = f"{CDN}/{key}"
    expected = None if hashes is None else hashes.get(url)
    if hashes is not None and not expected:
        raise ValueError(f"inventory has no verified checksum for {url}")
    # Reuse the original perp cache. Other series have overlapping basenames.
    path = cache / (Path(key).name if series == "perp_hour" else key.removeprefix("data/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    content, archive = _archive(url, path, expected)
    return content, path.stem, archive


def load_series(
    symbol: str, series: str, start: str, end: str, cache: Path,
    hashes: dict[str, str | None] | None = None, *, minute_offsets: tuple[int, ...] = (),
) -> Candles:
    validate_symbol(symbol)
    interval_ms = {"1h": HOUR_MS, "1m": MINUTE_MS}[SERIES[series].interval]
    if minute_offsets and (interval_ms != MINUTE_MS or not all(0 <= x < 60 for x in minute_offsets)):
        raise ValueError("minute offsets must select minutes within a minute-price series")

    def load(month: str):
        try:
            content, name, archive = _load_archive(symbol, series, month, cache, hashes)
            time_ms, opens, closes = _read_month(
                content, name, month, interval_ms, verify_close=True, allow_missing=interval_ms == HOUR_MS,
            )
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            raise ValueError(f"{symbol} {series} {month}: {error}") from error
        if minute_offsets:
            keep = np.isin((time_ms % HOUR_MS) // MINUTE_MS, minute_offsets)
            time_ms, opens, closes = time_ms[keep], opens[keep], closes[keep]
        return time_ms, opens, closes, archive

    with ThreadPoolExecutor(max_workers=8) as executor:
        times, opens, closes, archives = zip(*executor.map(load, inclusive_months(start, end)))
    return Candles(np.concatenate(times), np.concatenate(opens), np.concatenate(closes), archives)


def _funding_month(content: bytes, name: str, month: str) -> np.ndarray:
    with ZipFile(BytesIO(content)) as archive:
        with TextIOWrapper(archive.open(f"{name}.csv"), encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["calc_time", "funding_interval_hours", "last_funding_rate"]:
                raise ValueError("unexpected funding schema")
            rows = np.array([
                (int(row["calc_time"]), int(row["funding_interval_hours"]), float(row["last_funding_rate"]))
                for row in reader
            ])
    if len(rows) == 0:
        raise ValueError("empty funding archive")
    start = month_start(month)
    end = month_start(datetime.fromtimestamp((start / 1000) + 32 * 86400, timezone.utc).strftime("%Y-%m"))
    times, intervals, rates = rows.T
    if (np.any(times < start) or np.any(times >= end) or np.any(np.diff(times) <= 0)
            or np.any(intervals < 1) or np.any(intervals > 24) or not np.all(np.isfinite(rates))):
        raise ValueError("invalid, unordered or duplicate funding observations")
    return rows


def _settlement_marks(symbol: str, start: int, stop: int, cache: Path) -> tuple[dict, Archive]:
    path = cache / "settlement-marks" / f"{symbol}-{start}-{stop}.json"
    if path.is_file():
        content = path.read_bytes()
        rows = json.loads(content)
    else:
        rows = []
        cursor = start
        while cursor < stop:
            query = urlencode({"symbol": symbol, "startTime": cursor, "endTime": stop - 1, "limit": 1000})
            batch = json.loads(_download(f"{FUNDING_API}?{query}"))
            if not isinstance(batch, list):
                raise ValueError("funding history returned a non-list response")
            if not batch:
                break
            times = [int(row["fundingTime"]) for row in batch]
            if times[0] < cursor or times[-1] >= stop or any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError("invalid funding API pagination")
            rows.extend(batch)
            if len(batch) < 1000:
                break
            cursor = times[-1] + 1
        content = json.dumps(rows, separators=(",", ":")).encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, content)
    quoted = {
        int(row["fundingTime"]): (float(row["fundingRate"]), float(row["markPrice"]))
        for row in rows if row.get("markPrice") and row.get("symbol") == symbol
    }
    query = urlencode({"symbol": symbol, "startTime": start, "endTime": stop - 1})
    return quoted, Archive(f"{FUNDING_API}?{query}", hashlib.sha256(content).hexdigest())


def load_funding_schedule(
    symbol: str, start: str, end: str, cache: Path,
    hashes: dict[str, str | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[Archive, ...]]:
    validate_symbol(symbol)

    def load(month: str):
        try:
            content, name, archive = _load_archive(symbol, "funding", month, cache, hashes)
            return _funding_month(content, name, month), archive
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            raise ValueError(f"{symbol} funding {month}: {error}") from error

    with ThreadPoolExecutor(max_workers=8) as executor:
        rows, archives = zip(*executor.map(load, inclusive_months(start, end)))
    time, intervals, rates = np.concatenate(rows).T
    time_ms = time.astype(np.int64)
    if np.any(np.diff(time_ms) <= 0):
        raise ValueError(f"{symbol}: funding events overlap across months")
    return time_ms, rates, intervals.astype(int), archives


def load_funding(
    symbol: str, start: str, end: str, cache: Path, mark: Candles,
    hashes: dict[str, str | None] | None = None,
) -> Funding:
    time_ms, rates, intervals, archives = load_funding_schedule(symbol, start, end, cache, hashes)
    available = np.isfinite(mark.open_price)
    mark_time = mark.open_time_ms[available]
    mark_price = mark.open_price[available]
    mark_rows = np.searchsorted(mark_time, time_ms, side="right") - 1
    prices = np.full(len(time_ms), np.nan)
    age = np.full(len(time_ms), np.inf)
    known = mark_rows >= 0
    prices[known] = mark_price[mark_rows[known]]
    age[known] = time_ms[known] - mark_time[mark_rows[known]]
    observed = np.zeros(len(time_ms), dtype=bool)
    snapshot = None
    api_error = None
    try:
        quoted, snapshot = _settlement_marks(symbol, int(time_ms[0]), int(time_ms[-1]) + 1, cache)
    except (OSError, ValueError, KeyError) as error:
        quoted = {}
        api_error = str(error)
    for i, timestamp in enumerate(time_ms):
        quote = quoted.get(int(timestamp))
        if quote is not None and np.isclose(quote[0], rates[i], rtol=0, atol=1e-10):
            if np.isfinite(quote[1]) and quote[1] > 0:
                prices[i] = quote[1]
                observed[i] = True
    return Funding(time_ms, rates, intervals, prices, observed, archives, snapshot, api_error, age)


def closing_basis(perp: Candles, index: Candles) -> np.ndarray:
    if not np.array_equal(perp.open_time_ms, index.open_time_ms):
        raise ValueError("basis requires synchronized candle series")
    return np.r_[np.nan, perp.close_price[:-1] / index.close_price[:-1] - 1]
