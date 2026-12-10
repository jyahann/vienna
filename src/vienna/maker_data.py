"""Read public Binance futures book and trade samples on the collector clock."""

from __future__ import annotations

import csv
import gzip
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .inventory import validate_symbol
from .micro_data import TARDIS, utc_day_start

SOURCE = TARDIS.removesuffix("/quotes")
SECOND = 1_000_000
GRID = 300 * SECOND
MAX_BOOK_AGE = 2 * SECOND
LATENCY = 250_000
WAIT = 10 * SECOND
MARKOUT = SECOND
DAYS = ("2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01")
SIZES = {"BTCUSDT": 0.01, "ETHUSDT": 0.5, "SOLUSDT": 10.0}
COMMON = ["exchange", "symbol", "timestamp", "local_timestamp"]
BOOK = COMMON + [f"{side}[{i}].{field}" for i in range(5)
                 for side in ("asks", "bids") for field in ("price", "amount")]
TRADE = COMMON + ["id", "side", "price", "amount"]


@dataclass(frozen=True)
class Book:
    arrival: int
    exchange: int
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]

    def same_side(self, side: str) -> tuple[tuple[float, float], ...]:
        return self.bids if side == "buy" else self.asks


@dataclass(frozen=True)
class Trade:
    arrival: int
    exchange: int
    side: str
    price: float
    amount: float
    identifier: int


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive(cache: Path, symbol: str, day: str, kind: str) -> tuple[Path, dict]:
    validate_symbol(symbol)
    utc_day_start(day)
    url = f"{SOURCE}/{kind}/{day.replace('-', '/')}/{symbol}.csv.gz"
    path = cache / "tardis" / kind / day / f"{symbol}.csv.gz"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            try:
                with urlopen(url, timeout=40) as response:
                    expected = response.headers.get("Content-Length")
                    first = response.read(2)
                    if first != b"\x1f\x8b":
                        raise ValueError(f"not a gzip file: {url}")
                    output.write(first)
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        output.write(chunk)
                if expected is not None and output.tell() != int(expected):
                    raise ValueError(f"incomplete download: {url}")
                output.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    return path, {"url": url, "bytes": path.stat().st_size, "sha256": _digest(path)}


def _levels(row: list[str], offset: int, descending: bool) -> tuple[tuple[float, float], ...]:
    prices = []
    for col in range(offset, len(BOOK), 4):
        price, amount = row[col:col + 2]
        if not price and not amount:
            break
        p, q = float(price), float(amount)
        if not (math.isfinite(p) and math.isfinite(q) and p > 0 and q > 0):
            raise ValueError("invalid depth price or quantity")
        if prices and (p >= prices[-1][0] if descending else p <= prices[-1][0]):
            raise ValueError("depth levels are duplicated or out of order")
        prices.append((p, q))
    return tuple(prices)


def read_windows(cache: Path, symbol: str, day: str, kind: str) -> tuple[dict, dict]:
    path, manifest = archive(cache, symbol, day, kind)
    start = utc_day_start(day) * 1000
    stop = start + 86_400 * SECOND
    windows = {}
    book = kind == "book_snapshot_5"
    header = BOOK if book else TRADE
    rows = kept = duplicates = trade_gaps = exchange_inversions = invalid_books = 0
    first = previous = previous_exchange = previous_id = None
    gap_windows, seen = set(), {}
    current_window = None
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        if next(reader, None) != header:
            raise ValueError(f"unexpected schema in {path}")
        for row in reader:
            if len(row) != len(header) or row[0] != "binance-futures" or row[1] != symbol:
                raise ValueError(f"unexpected row in {path}")
            arrived, exchange = int(row[3]), int(row[2])
            if not start <= arrived < stop or exchange <= 0 or (previous is not None and arrived < previous):
                raise ValueError(f"invalid collector or exchange clock in {path}")
            if first is None:
                first = arrived
            exchange_inversions += previous_exchange is not None and exchange < previous_exchange
            previous, previous_exchange = arrived, exchange
            rows += 1
            grid = start + ((arrived - start + MAX_BOOK_AGE) // GRID) * GRID
            if grid == start or grid >= stop or arrived > grid + LATENCY + WAIT + MARKOUT:
                continue
            if book:
                bids, asks = _levels(row, 6, True), _levels(row, 4, False)
                invalid_books += not bids or not asks or bids[0][0] >= asks[0][0]
                record = Book(arrived, exchange, bids, asks)
            else:
                identifier, side, price, size = int(row[4]), row[5], float(row[6]), float(row[7])
                if grid != current_window:
                    current_window = grid
                    previous_id = None
                    seen.clear()
                details = (exchange, side, price, size)
                if identifier in seen:
                    if details != seen[identifier]:
                        raise ValueError(f"conflicting duplicate trade ID in {path}")
                    duplicates += 1
                    continue
                if previous_id is not None and identifier != previous_id + 1:
                    trade_gaps += 1
                    gap_windows.add(grid)
                seen[identifier] = details
                previous_id = identifier
                if not (side in {"buy", "sell"} and math.isfinite(price * size) and price > 0 and size > 0):
                    raise ValueError(f"invalid aggressor, price or quantity in {path}")
                record = Trade(arrived, exchange, side, price, size, identifier)
            windows.setdefault(grid, []).append(record)
            kept += 1
    if first is None:
        raise ValueError(f"empty file: {path}")
    return windows, manifest | {"rows": rows, "window_rows": kept, "duplicate_window_trades": duplicates,
                                "window_trade_id_discontinuities": trade_gaps, "exchange_clock_inversions": exchange_inversions,
                                "trade_id_gap_windows_us": sorted(gap_windows),
                                "invalid_window_books": invalid_books, "first_arrival_us": first, "last_arrival_us": previous}
