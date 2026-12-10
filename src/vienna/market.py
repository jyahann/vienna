"""Load verified hourly USD-M futures candles from Binance Public Data."""

from __future__ import annotations

import csv
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO, TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np

ARCHIVE_ROOT = "https://data.binance.vision/data/futures/um/monthly/klines"
HOUR_MS = 3_600_000


@dataclass(frozen=True)
class Archive:
    url: str
    sha256: str


@dataclass(frozen=True)
class Candles:
    open_time_ms: np.ndarray
    open_price: np.ndarray
    close_price: np.ndarray
    archives: tuple[Archive, ...]

    @property
    def returns(self) -> np.ndarray:
        return self.close_price / self.open_price - 1


def inclusive_months(start: str, end: str) -> list[str]:
    if not all(re.fullmatch(r"[0-9]{4}-[0-9]{2}", value) for value in (start, end)):
        raise ValueError("months must use YYYY-MM")
    current = datetime.strptime(start, "%Y-%m")
    final = datetime.strptime(end, "%Y-%m")
    if current > final:
        raise ValueError("start month must come before or equal the end month")

    months = []
    while current < final:
        months.append(current.date().isoformat()[:7])
        current = (current + timedelta(days=32)).replace(day=1)
    months.append(end)
    return months


def load_candles(symbol: str, start: str, end: str, cache_dir: Path) -> Candles:
    if not re.fullmatch(r"[A-Z0-9]{2,24}", symbol):
        raise ValueError("symbol must contain 2 to 24 uppercase letters or digits")
    months = inclusive_months(start, end)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=min(6, len(months))) as executor:
        monthly = list(executor.map(lambda month: _load_month(symbol, month, cache_dir), months))

    times, opens, closes, archives = zip(*monthly)
    return Candles(
        open_time_ms=np.concatenate(times),
        open_price=np.concatenate(opens),
        close_price=np.concatenate(closes),
        archives=archives,
    )


def _load_month(
    symbol: str, month: str, cache_dir: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Archive]:
    name = f"{symbol}-1h-{month}"
    url = f"{ARCHIVE_ROOT}/{symbol}/1h/{name}.zip"
    try:
        content, archive = _archive(url, cache_dir / f"{name}.zip")
        times, opens, closes = _read_month(content, name, month)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        raise ValueError(f"{name}: {error}") from error
    return times, opens, closes, archive


def _download(url: str) -> bytes:
    try:
        with urlopen(url, timeout=25) as response:
            return response.read()
    except HTTPError as error:
        if error.code not in {429, 500, 502, 503, 504}:
            raise
    except (TimeoutError, URLError):
        pass
    with urlopen(url, timeout=25) as response:
        return response.read()


def _archive(url: str, path: Path, expected: str | None = None) -> tuple[bytes, Archive]:
    checksum_path = path.with_suffix(".zip.CHECKSUM")
    if path.is_file() and (expected is not None or checksum_path.is_file()):
        content = path.read_bytes()
        digest = expected or _digest(checksum_path.read_text(encoding="ascii"))
        if hashlib.sha256(content).hexdigest() == digest:
            return content, Archive(url, digest)

    checksum = expected or _download(url + ".CHECKSUM").decode("ascii")
    digest = _digest(checksum)
    content = _download(url)
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("archive failed SHA-256 verification")

    _write_atomic(path, content)
    _write_atomic(checksum_path, checksum.encode("ascii"))
    return content, Archive(url, digest)


def _digest(checksum: str) -> str:
    match = re.match(r"([0-9a-fA-F]{64})(?:\s|$)", checksum)
    if match is None:
        raise ValueError("invalid SHA-256 checksum")
    return match[1].lower()


def _write_atomic(path: Path, content: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def _read_month(
    content: bytes, name: str, month: str, interval_ms: int = HOUR_MS, *, verify_close: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    start = datetime.strptime(month, "%Y-%m").replace(tzinfo=timezone.utc)
    end = (start + timedelta(days=32)).replace(day=1)
    expected = np.arange(
        int(start.timestamp() * 1000), int(end.timestamp() * 1000), interval_ms
    )

    with ZipFile(BytesIO(content)) as archive:
        with TextIOWrapper(archive.open(f"{name}.csv"), encoding="utf-8") as stream:
            reader = csv.reader(stream)
            first = next(reader, [])
            rows = list(reader)
            if first and first[0] != "open_time":
                rows.insert(0, first)
    if len(rows) != len(expected) or any(len(row) != 12 for row in rows):
        raise ValueError("expected a complete month of 12-column candles")
    timestamps = np.array([int(row[0]) for row in rows], dtype=np.int64)
    scale = 1000 if np.array_equal(timestamps, expected * 1000) else 1
    if not np.array_equal(timestamps, expected * scale):
        raise ValueError("candle timestamps are missing, duplicated, out of order, or in mixed units")
    if verify_close:
        close_times = np.array([int(row[6]) for row in rows], dtype=np.int64)
        if not np.array_equal(close_times, (expected + interval_ms) * scale - 1):
            raise ValueError("candle closing timestamps are inconsistent")

    prices = np.array([(float(row[1]), float(row[4])) for row in rows])
    if not np.all(np.isfinite(prices) & (prices > 0)):
        raise ValueError("open and close prices must be finite and positive")
    return expected, prices[:, 0], prices[:, 1]
