"""Read timestamped aggregate trades, captured quotes and interest snapshots."""

from __future__ import annotations

import csv
import gzip
import hashlib
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from io import BytesIO, TextIOWrapper
from itertools import chain
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .inventory import CDN, validate_symbol
from .market import _archive, _download, _write_atomic
from .micro_inventory import daily_key
from .protocol import DAY_MS
from .research_data import MINUTE_MS

TARDIS = "https://datasets.tardis.dev/v1/binance-futures/quotes"
TRADE_COLUMNS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]
QUOTE_COLUMNS = ["exchange", "symbol", "timestamp", "local_timestamp", "ask_amount", "ask_price", "bid_price", "bid_amount"]


@dataclass(frozen=True)
class Trades:
    time_ms: np.ndarray
    price: np.ndarray
    notional: np.ndarray
    aggressor: np.ndarray


@dataclass(frozen=True)
class Quotes:
    arrival_us: np.ndarray
    exchange_us: np.ndarray
    bid: np.ndarray
    ask: np.ndarray


def utc_day_start(day: str) -> int:
    return (date.fromisoformat(day) - date(1970, 1, 1)).days * DAY_MS


def _sorted_columns(rows: list[tuple], columns: tuple) -> tuple:
    if not rows:
        return tuple(np.array([], dtype=kind) for kind in columns)
    data = tuple(np.asarray(values, dtype=kind) for values, kind in zip(zip(*rows), columns, strict=True))
    order = np.argsort(data[0], kind="stable")
    return tuple(values[order] for values in data)


def _daily_archive(entry: dict, cache: Path) -> tuple[bytes, str]:
    key = daily_key(entry["symbol"], entry["series"], entry["day"])
    path = cache / key.removeprefix("data/")
    path.parent.mkdir(parents=True, exist_ok=True)
    if entry["status"] != "available" or not entry["sha256"]:
        raise ValueError(f"verified archive unavailable for {key}")
    # Use the canonical source rather than following a URL from a manifest.
    return _archive(f"{CDN}/{key}", path, entry["sha256"])[0], path.stem


def load_trade_day(entry: dict, cache: Path, wanted_minutes: set[int]) -> tuple[Trades, dict]:
    content, name = _daily_archive(entry, cache)
    day_start = utc_day_start(entry["day"])
    rows = []
    count, gaps = 0, 0
    first_stamp, last_stamp, previous = day_start + DAY_MS, day_start, None
    with ZipFile(BytesIO(content)) as bundle, TextIOWrapper(bundle.open(f"{name}.csv"), encoding="utf-8") as stream:
        reader = csv.reader(stream)
        first = next(reader, [])
        if first and first != TRADE_COLUMNS and not first[0].isdigit():
            raise ValueError(f"unexpected aggregate trade schema in {name}")
        records = chain([first], reader) if first and first != TRADE_COLUMNS else reader
        for record in records:
            if len(record) != len(TRADE_COLUMNS):
                raise ValueError(f"invalid aggregate trade row in {name}")
            trade_id, stamp = int(record[0]), int(record[5])
            if not day_start <= stamp < day_start + DAY_MS:
                raise ValueError(f"trade outside archive day in {name}")
            if previous is not None:
                if trade_id <= previous:
                    raise ValueError(f"duplicate or unordered aggregate trade ID in {name}")
                gaps += trade_id - previous - 1
            previous = trade_id
            count += 1
            first_stamp = min(first_stamp, stamp)
            last_stamp = max(last_stamp, stamp)
            if stamp // MINUTE_MS not in wanted_minutes:
                continue
            price, size = float(record[1]), float(record[2])
            maker = record[6].casefold()
            if not (math.isfinite(price * size) and price > 0 and size > 0 and maker in {"true", "false"}):
                raise ValueError(f"invalid trade price, quantity or maker flag in {name}")
            rows.append((stamp, price, price * size, -1 if maker == "true" else 1))
    if count == 0:
        raise ValueError(f"empty trade archive in {name}")
    return Trades(*_sorted_columns(rows, (np.int64, float, float, np.int8))), {
        "rows": count, "window_rows": len(rows), "id_gaps": gaps, "first_ms": first_stamp, "last_ms": last_stamp,
    }


def load_quotes(symbol: str, day: str, cache: Path, wanted_minutes: set[int]) -> tuple[Quotes, dict]:
    validate_symbol(symbol)
    utc_day_start(day)
    path = cache / "tardis" / day / f"{symbol}.csv.gz"
    url = f"{TARDIS}/{day.replace('-', '/')}/{symbol}.csv.gz"
    if not path.is_file():
        content = _download(url)
        if not content.startswith(b"\x1f\x8b"):
            raise ValueError(f"invalid gzip response for {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = []
    count, invalid = 0, 0
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != QUOTE_COLUMNS:
            raise ValueError(f"unexpected quote schema in {url}")
        for record in reader:
            if len(record) != len(QUOTE_COLUMNS):
                raise ValueError(f"invalid quote row in {url}")
            count += 1
            arrived = int(record[3])
            if arrived // (MINUTE_MS * 1000) not in wanted_minutes:
                continue
            if record[:2] != ["binance-futures", symbol]:
                raise ValueError(f"wrong market or symbol in {url}")
            if not record[5] or not record[6]:
                invalid += 1
                rows.append((arrived, int(record[2]), np.nan, np.nan))
                continue
            bid, ask = float(record[6]), float(record[5])
            if not (math.isfinite(bid) and math.isfinite(ask) and 0 < bid <= ask):
                invalid += 1
                bid, ask = np.nan, np.nan
            rows.append((arrived, int(record[2]), bid, ask))
    if not count:
        raise ValueError(f"empty quote archive in {url}")
    return Quotes(*_sorted_columns(rows, (np.int64, np.int64, float, float))), {
        "url": url, "sha256": digest, "rows": count, "window_rows": len(rows), "invalid_window_quotes": invalid,
        "clock": "collector arrival time in microseconds", "publication": "vendor first-day-of-month sample",
    }


def load_interest_day(entry: dict, cache: Path) -> tuple[list[dict], dict]:
    content, name = _daily_archive(entry, cache)
    start = utc_day_start(entry["day"])
    step = 5 * MINUTE_MS
    snapshots = []
    seen = set()
    out_of_order = 0
    previous = start - 1
    with ZipFile(BytesIO(content)) as bundle, TextIOWrapper(bundle.open(f"{name}.csv"), encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"create_time", "symbol", "sum_open_interest", "sum_open_interest_value"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"unexpected open-interest schema in {name}")
        for row in reader:
            timestamp = datetime.fromisoformat(row["create_time"])
            time_ms = int(timestamp.replace(tzinfo=timezone.utc).timestamp() * 1000)
            quantity, value = float(row["sum_open_interest"]), float(row["sum_open_interest_value"])
            if (row["symbol"] != entry["symbol"] or not start <= time_ms < start + DAY_MS or time_ms in seen
                    or (time_ms - start) % step or not (math.isfinite(quantity) and math.isfinite(value))
                    or quantity <= 0 or value <= 0):
                raise ValueError(f"invalid or duplicate open-interest snapshot in {name}")
            seen.add(time_ms)
            out_of_order += time_ms < previous
            previous = time_ms
            snapshots.append({
                "observation_ms": time_ms, "publication_ms": None,
                "archive_last_modified_utc": entry["object_last_modified_utc"],
                "open_interest_quantity": quantity, "open_interest_value": value,
            })
    snapshots.sort(key=lambda row: row["observation_ms"])
    missing = sorted(set(range(start, start + DAY_MS, step)) - seen)
    return snapshots, {
        "rows": len(snapshots), "missing_observation_ms": missing, "source_order_inversions": out_of_order,
        "publication_time_available": False,
    }
