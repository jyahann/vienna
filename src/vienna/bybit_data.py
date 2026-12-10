"""Read public Bybit V5 USDT spot, perpetual and funding data for carry."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import sleep
from urllib.parse import urlencode

import numpy as np

from .inventory import validate_symbol
from .market import Archive, Candles, HOUR_MS, _download, _write_atomic
from .protocol import DAY_MS
from .research_data import MINUTE_MS, Funding

BYBIT = "https://api.bybit.com/v5/market"
FUNDING_PAGE = 200
KLINE_PAGE = 1000


@dataclass(frozen=True)
class BybitCarryData:
    candles: dict[str, Candles]
    funding: Funding
    mark_archives: tuple[Archive, ...]
    instruments: tuple[dict, ...]


def _request(endpoint: str, cache: Path, **parameters) -> tuple[dict, int, Archive]:
    query = urlencode(sorted(parameters.items()))
    url = f"{BYBIT}/{endpoint}?{query}"
    key = hashlib.sha256(query.encode()).hexdigest()
    path = cache / endpoint.replace("/", "-") / f"{key}.json"
    cached = path.is_file()
    if cached:
        content = path.read_bytes()
        body = json.loads(content)
    else:
        for attempt in range(4):
            content = _download(url)
            body = json.loads(content)
            if body.get("retCode") not in {429, 10000, 10006, 10016} or attempt == 3:
                break
            sleep(0.5 * 2**attempt)
    result = body.get("result")
    if body.get("retCode") != 0 or not isinstance(result, dict) or not isinstance(result.get("list"), list):
        raise ValueError(f"Bybit {endpoint} ({query}): {body.get('retCode')} {body.get('retMsg')}")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not _write_atomic(path, content, replace=False):
            # Another process published this request first. Preserve its exact
            # response bytes, including the server timestamp used in the hash.
            content = path.read_bytes()
            body = json.loads(content)
            result = body["result"]
    return result, int(body["time"]), Archive(url, hashlib.sha256(content).hexdigest())


def _instruments(symbol: str, cache: Path) -> tuple[dict, ...]:
    instruments = []
    for category in ("linear", "spot"):
        result, observed_ms, archive = _request("instruments-info", cache, category=category, symbol=symbol)
        if result.get("category") != category or len(result["list"]) != 1:
            raise ValueError(f"Bybit {symbol} {category}: expected one instrument specification")
        view = result["list"][0]
        if view.get("symbol") != symbol or not view.get("baseCoin") or view.get("quoteCoin") != "USDT":
            raise ValueError(f"Bybit {symbol}: expected a USDT-quoted instrument")
        instruments.append({"category": category, "observed_ms": observed_ms, "archive": vars(archive), "spec": view})
    perp, spot = (record["spec"] for record in instruments)
    if perp.get("contractType") != "LinearPerpetual" or perp.get("settleCoin") != "USDT" or perp["baseCoin"] != spot["baseCoin"]:
        raise ValueError(f"Bybit {symbol}: expected matched spot and USDT-settled linear perpetual")
    return tuple(instruments)


def _kline_page(endpoint: str, symbol: str, category: str, start: int, count: int, minutes: int, cache: Path) -> Candles:
    step = minutes * MINUTE_MS
    stop = start + count * step
    result, server_ms, archive = _request(
        endpoint, cache, symbol=symbol, category=category, interval=minutes,
        start=start, end=stop - 1, limit=count,
    )
    rows = result["list"]
    length = 5 if endpoint == "mark-price-kline" else 7
    if result.get("category") != category or result.get("symbol") != symbol or any(len(row) != length for row in rows):
        raise ValueError(f"Bybit {symbol} {category}: unexpected {endpoint} schema")
    expected = np.arange(start, stop, step, dtype=np.int64)
    timestamps = np.array([int(row[0]) for row in reversed(rows)], dtype=np.int64)
    if server_ms < stop or not np.array_equal(timestamps, expected):
        raise ValueError(f"Bybit {symbol} {category}: missing, duplicate or unclosed {endpoint} candles at {start}")
    prices = np.array([(float(row[1]), float(row[4])) for row in reversed(rows)])
    if not np.all(np.isfinite(prices) & (prices > 0)):
        raise ValueError(f"Bybit {symbol} {category}: invalid {endpoint} price at {start}")
    return Candles(timestamps, prices[:, 0], prices[:, 1], (archive,))


def _concatenate(pages: list[Candles]) -> Candles:
    return Candles(
        np.concatenate([page.open_time_ms for page in pages]),
        np.concatenate([page.open_price for page in pages]),
        np.concatenate([page.close_price for page in pages]),
        tuple(archive for page in pages for archive in page.archives),
    )


def _funding_rows(symbol: str, start: int, stop: int, cache: Path) -> tuple[np.ndarray, np.ndarray, tuple[Archive, ...]]:
    archives = []
    rows = []
    cursor = stop - 1
    while cursor >= start:
        result, server_ms, archive = _request(
            "funding/history", cache, symbol=symbol, category="linear", startTime=start, endTime=cursor, limit=FUNDING_PAGE,
        )
        if result.get("category") != "linear" or server_ms < stop:
            raise ValueError(f"Bybit {symbol}: invalid funding response or range extends into the future")
        archives.append(archive)
        batch = result["list"]
        if any(item.get("symbol") != symbol for item in batch):
            raise ValueError(f"Bybit {symbol}: mixed instruments in funding history")
        times = [int(item["fundingRateTimestamp"]) for item in batch]
        if times and (times[0] > cursor or times[-1] < start or any(a <= b for a, b in zip(times, times[1:]))):
            raise ValueError(f"Bybit {symbol}: overlapping or unordered funding pages")
        rows.extend(zip(times, (float(item["fundingRate"]) for item in batch), strict=True))
        if len(batch) < FUNDING_PAGE:
            break
        cursor = times[-1] - 1
    if len(rows) < 2:
        raise ValueError(f"Bybit {symbol}: funding history has fewer than two observed events")
    time = np.array([timestamp for timestamp, _ in reversed(rows)], dtype=np.int64)
    rates = np.array([rate for _, rate in reversed(rows)])
    if not np.all(np.isfinite(rates)):
        raise ValueError(f"Bybit {symbol}: invalid funding rate")
    return time, rates, tuple(archives)


def load_bybit_carry(symbol: str, schedule: np.ndarray, cache: Path) -> BybitCarryData:
    validate_symbol(symbol)
    if len(schedule) < 2 or np.any(schedule % HOUR_MS) or np.any(np.diff(schedule) < HOUR_MS):
        raise ValueError("Bybit carry requires ordered hourly boundaries with space for delayed fills")
    instruments = _instruments(symbol, cache)
    start = int(schedule[0]) - DAY_MS
    stop = int(schedule[-1]) + HOUR_MS
    time, rates, archives = _funding_rows(symbol, start, stop, cache)
    if time[0] >= schedule[0] or time[-1] < schedule[-1] - DAY_MS:
        raise ValueError(f"Bybit {symbol}: incomplete settlement coverage at the comparison boundary")
    mark_starts = list(range(start, stop, KLINE_PAGE * HOUR_MS))
    jobs = [
        ("kline", symbol, category, int(timestamp), 3, 1, cache)
        for category in ("linear", "spot") for timestamp in schedule
    ] + [
        ("mark-price-kline", symbol, "linear", timestamp, min(KLINE_PAGE, (stop - timestamp) // HOUR_MS), 60, cache)
        for timestamp in mark_starts
    ]
    with ThreadPoolExecutor(max_workers=12) as pool:
        pages = list(pool.map(lambda job: _kline_page(*job), jobs))
    n = len(schedule)
    candles = {"perp": _concatenate(pages[:n]), "spot": _concatenate(pages[n:2 * n])}
    mark = _concatenate(pages[2 * n:])
    mark_rows = np.searchsorted(mark.open_time_ms, time, side="right") - 1
    # History provides an actual settlement rate/time but no payment mark.
    delta = np.diff(time) / HOUR_MS
    funding = Funding(
        time, rates, np.r_[delta[0], delta], mark.open_price[mark_rows], np.zeros(len(time), dtype=bool), archives,
        proxy_age_ms=time - mark.open_time_ms[mark_rows],
    )
    return BybitCarryData(candles, funding, mark.archives, instruments)
