"""Download a reproducible, timestamped pilot panel for Binance USDⓈ-M."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO, TextIOWrapper
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from xml.etree import ElementTree
from zipfile import ZipFile

from .inventory import BUCKET, CDN, DEFAULT_SYMBOLS
from .market import _archive, _download, _write_atomic, inclusive_months
from .protocol import DAY_MS, source_revision
from .research_data import _funding_month, month_start

ROOT = "data/futures/um/monthly"
CANDIDATES = f"{ROOT}/fundingRate/"
SERIES = {"trade": "klines", "index": "indexPriceKlines", "funding": "fundingRate"}
PILOT_PREFIX = "Vienna point-in-time pilot/"
PILOT_BYTE_LIMIT = 20
HISTORY_START = "2026-06"
HISTORY_END = "2026-11"


def epoch(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp() * 1000)


@dataclass(frozen=True)
class Notice:
    symbol: str
    released_ms: int
    known_ms: int
    reduce_only_ms: int
    settlement_ms: int
    url: str


def _notice(symbol: str, published: str, reduced: str, halted: str, code: str, updated: str | None = None) -> Notice:
    return Notice(symbol, epoch(published), epoch(updated or published), epoch(reduced), epoch(halted),
                  f"https://www.binance.com/en/support/announcement/detail/{code}")


NOTICES = (
    _notice("IPUSDT", "2026-06-25 17:00:06.669", "2026-06-28 08:30", "2026-06-28 09:00", "5702f93568604ea7bfd2f4233f054bd1"),
    _notice("AERGOUSDT", "2026-07-21 14:15:14.244", "2026-07-24 06:00", "2026-07-24 06:30", "f0e3fc835b9545759e4279c64b200389"),
    *(_notice(symbol, "2026-10-01 02:45:13.435", "2026-10-05 08:30", "2026-10-05 09:00",
              "2f1a743334f044abbd82e34093c7b771", "2026-10-01 03:39")
      for symbol in ("PROMPTUSDT", "PUMPBTCUSDT", "1000000BOBUSDT")),
    *(_notice(symbol, "2026-10-21 09:30:01.882", "2026-10-21 09:30", "2026-10-23 09:00",
              "c30e6891afa54651ba950f8af144f861") for symbol in ("PTBUSDT", "MITOUSDT")),
)


def in_pilot(symbol: str) -> bool:
    return symbol in DEFAULT_SYMBOLS or hashlib.sha256(f"{PILOT_PREFIX}{symbol}".encode()).digest()[0] < PILOT_BYTE_LIMIT


def _catalog(cache: Path) -> tuple[list[str], list[dict]]:
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    params = {"list-type": "2", "prefix": CANDIDATES, "delimiter": "/"}
    sources = []
    symbols = set()
    while True:
        url = BUCKET + "?" + urlencode(params)
        path = cache / "catalog" / (hashlib.sha256(url.encode()).hexdigest() + ".xml")
        if not path.is_file():
            content = _download(url)
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(path, content, replace=False)
        content = path.read_bytes()
        page = ElementTree.fromstring(content)
        sources.append({"url": url, "sha256": hashlib.sha256(content).hexdigest()})
        for node in page.findall("s3:CommonPrefixes/s3:Prefix", namespace):
            symbol = (node.text or "").removeprefix(CANDIDATES).rstrip("/")
            if re.fullmatch(r"[A-Z0-9]{1,24}USDT", symbol):
                symbols.add(symbol)
        continuation = page.findtext("s3:NextContinuationToken", namespaces=namespace)
        if not continuation:
            return sorted(symbols), sources
        params["continuation-token"] = continuation


def _day_bars(content: bytes, name: str, month: str) -> list[list]:
    lower = month_start(month)
    month_date = datetime.fromtimestamp(lower / 1000, timezone.utc)
    upper = int((month_date + timedelta(days=32)).replace(day=1).timestamp() * 1000)
    rows = []
    previous = lower - DAY_MS
    with ZipFile(BytesIO(content)) as zip_file, TextIOWrapper(zip_file.open(f"{name}.csv"), encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if row and row[0] == "open_time":
                continue
            if len(row) != 12:
                raise ValueError(f"{name}: expected 12 fields per daily candle")
            stamp, close_ms = int(row[0]), int(row[6])
            open_price, close_price, turnover = float(row[1]), float(row[4]), float(row[7])
            if (not lower <= stamp < upper or stamp <= previous or stamp % DAY_MS
                    or not stamp <= close_ms < stamp + DAY_MS or not math.isfinite(turnover) or turnover < 0
                    or not all(math.isfinite(price) and price > 0 for price in (open_price, close_price))):
                raise ValueError(f"{name}: invalid or duplicate daily candle {stamp}")
            rows.append([stamp, open_price, close_price, turnover, close_ms == stamp + DAY_MS - 1])
            previous = stamp
    if not rows:
        raise ValueError(f"{name}: empty daily archive")
    return rows


def _read_part(symbol: str, kind: str, month: str, cache: Path) -> tuple[str, str, list[list], dict]:
    interval = "fundingRate" if kind == "funding" else "1d"
    folder = f"{ROOT}/{SERIES[kind]}/{symbol}"
    if kind != "funding":
        folder += "/1d"
    name = f"{symbol}-{interval}-{month}"
    key = f"{folder}/{name}.zip"
    url = f"{CDN}/{key}"
    path = cache / key.removeprefix("data/")
    path.parent.mkdir(parents=True, exist_ok=True)
    evidence = {"symbol": symbol, "series": kind, "month": month, "url": url}
    try:
        content, archive = _archive(url, path)
    except HTTPError as error:
        if error.code != 404:
            raise
        return symbol, kind, [], evidence | {"status": "archive unavailable"}
    if kind == "funding":
        rows = [[int(stamp), int(interval), float(rate)] for stamp, interval, rate in _funding_month(content, name, month)]
    else:
        rows = _day_bars(content, name, month)
    return symbol, kind, rows, evidence | {"status": "verified", "sha256": archive.sha256, "rows": len(rows)}


def build_panel(cache: Path, destination: Path) -> dict:
    names, sources = _catalog(cache)
    audit_symbols = {notice.symbol for notice in NOTICES}
    selected = sorted({symbol for symbol in names if in_pilot(symbol)} | audit_symbols)
    months = inclusive_months(HISTORY_START, HISTORY_END)
    jobs = [(symbol, kind, month, cache) for symbol in selected for kind in SERIES for month in months]
    symbols = {symbol: {kind: [] for kind in SERIES} for symbol in selected}
    evidence = []
    print(f"Checking {len(jobs)} archives for {len(selected)} historical symbols", flush=True)
    with ThreadPoolExecutor(max_workers=20) as executor:
        for count, (symbol, kind, rows, row) in enumerate(executor.map(lambda job: _read_part(*job), jobs), 1):
            symbols[symbol][kind].extend(rows)
            evidence.append(row)
            if count % 200 == 0:
                print(f"Checked {count}/{len(jobs)} archives", flush=True)
    data = {
        "source": source_revision(), "calendar_months_utc": [HISTORY_START, HISTORY_END],
        "catalog_symbol_count": len(names), "catalog_snapshots": sources,
        "pilot_hash_prefix": PILOT_PREFIX, "pilot_byte_limit": PILOT_BYTE_LIMIT,
        "anchors": DEFAULT_SYMBOLS, "notices": [asdict(notice) for notice in NOTICES],
        "audit_only_symbols": [symbol for symbol in selected if not in_pilot(symbol)],
        "archives": evidence, "data": symbols,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(destination, (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode())
    return data
