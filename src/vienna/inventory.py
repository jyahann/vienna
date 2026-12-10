"""Inventory Binance research archives and record their published checksums."""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree

from .market import _digest, _write_atomic, inclusive_months

CDN = "https://data.binance.vision"
BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


@dataclass(frozen=True)
class Series:
    market: str
    kind: str
    interval: str = ""

    def prefix(self, symbol: str) -> str:
        interval = f"/{self.interval}" if self.interval else ""
        return f"data/{self.market}/monthly/{self.kind}/{symbol}{interval}/"

    def key(self, symbol: str, month: str) -> str:
        return f"{self.prefix(symbol)}{symbol}-{self.interval or self.kind}-{month}.zip"


SERIES = {
    "perp_hour": Series("futures/um", "klines", "1h"),
    "perp_minute": Series("futures/um", "klines", "1m"),
    "mark_hour": Series("futures/um", "markPriceKlines", "1h"),
    "index_hour": Series("futures/um", "indexPriceKlines", "1h"),
    "funding": Series("futures/um", "fundingRate"),
    "spot_hour": Series("spot", "klines", "1h"),
    "spot_minute": Series("spot", "klines", "1m"),
}


@dataclass(frozen=True)
class InventoryRow:
    symbol: str
    series: str
    month: str
    url: str
    status: str
    bytes: int | None
    sha256: str | None


@dataclass(frozen=True)
class ArchiveObject:
    size: int
    last_modified: str


def validate_symbol(symbol: str) -> str:
    if re.fullmatch(r"[A-Z0-9]{2,24}", symbol) is None:
        raise ValueError("symbol must contain 2 to 24 uppercase letters or digits")
    return symbol


def _list_objects(prefix: str) -> dict[str, ArchiveObject]:
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    query = {"list-type": "2", "prefix": prefix}
    objects = {}
    while True:
        with urlopen(f"{BUCKET}?{urlencode(query)}", timeout=25) as response:
            page = ElementTree.fromstring(response.read())
        for item in page.findall("s3:Contents", namespace):
            key = item.findtext("s3:Key", namespaces=namespace)
            size = item.findtext("s3:Size", namespaces=namespace)
            modified = item.findtext("s3:LastModified", namespaces=namespace)
            if key is None or size is None or modified is None:
                raise ValueError(f"invalid inventory entry for {prefix}")
            objects[key] = ArchiveObject(int(size), modified)
        token = page.findtext("s3:NextContinuationToken", namespaces=namespace)
        if not token:
            return objects
        query["continuation-token"] = token


def _inventory_row(item: tuple[str, str, str, str, dict[str, ArchiveObject]]) -> InventoryRow:
    symbol, series, month, key, objects = item
    url = f"{CDN}/{key}"
    checksum_key = key + ".CHECKSUM"
    status = "available" if checksum_key in objects else "missing checksum"
    if key not in objects:
        status = "missing archive"
    digest = None
    if status == "available":
        with urlopen(url + ".CHECKSUM", timeout=25) as response:
            checksum = response.read().decode("ascii")
        digest = _digest(checksum)
    return InventoryRow(symbol, series, month, url, status, objects[key].size if key in objects else None, digest)


def inventory(symbols: tuple[str, ...], start: str, end: str) -> dict:
    months = inclusive_months(start, end)
    catalog = [(validate_symbol(symbol), name, spec) for symbol in symbols for name, spec in SERIES.items()]
    with ThreadPoolExecutor(max_workers=20) as executor:
        listings = list(executor.map(lambda row: _list_objects(row[2].prefix(row[0])), catalog))
        items = [
            (symbol, name, month, spec.key(symbol, month), objects)
            for (symbol, name, spec), objects in zip(catalog, listings, strict=True)
            for month in months
        ]
        rows = list(executor.map(_inventory_row, items))
    coverage = []
    for symbol, name, spec in catalog:
        selected = [row for row in rows if row.symbol == symbol and row.series == name]
        available = [row.month for row in selected if row.status == "available"]
        coverage.append({
            "symbol": symbol,
            "series": name,
            "interval": spec.interval or "funding event",
            "timestamp_units": "ms or µs" if spec.market == "spot" else "ms",
            "schema": (
                "calc_time,funding_interval_hours,last_funding_rate"
                if name == "funding" else "Binance 12-column OHLCV kline"
            ),
            "rate_units": "fraction of mark notional" if name == "funding" else None,
            "first_available_month": available[0] if available else None,
            "last_available_month": available[-1] if available else None,
            "available_months": len(available),
            "missing_months": [row.month for row in selected if row.status != "available"],
        })
    return {"requested_months": [start, end], "coverage": coverage, "archives": [asdict(row) for row in rows]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, prog="vienna inventory")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--start", default="2021-01")
    parser.add_argument("--end", default="2026-11")
    parser.add_argument("--output", type=Path, default=Path("runs/inventory.json"))
    args = parser.parse_args(argv)
    try:
        result = inventory(tuple(dict.fromkeys(args.symbols)), args.start, args.end)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(args.output, (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode())
    except (OSError, ValueError, ElementTree.ParseError) as error:
        parser.exit(1, f"Vienna inventory: {error}\n")
    print(args.output)
