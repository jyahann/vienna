"""Audit coverage of daily futures trades, best quotes and open interest."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from .inventory import CDN, _list_objects, validate_symbol
from .market import _digest, _download

DAILY_ROOT = "data/futures/um/daily"
DAILY_SERIES = ("aggTrades", "bookTicker", "metrics")
SAMPLE_WINDOWS = {
    "march_2024": ("2024-03-01", "2024-03-03"),
    "november_2026": ("2026-11-01", "2026-11-03"),
}


def day_range(start: str, end: str, *, buffer_days: int = 0) -> list[str]:
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    if a.isoformat() != start or b.isoformat() != end or a > b:
        raise ValueError("provide an ordered date range in YYYY-MM-DD")
    return [(a + timedelta(days=i)).isoformat() for i in range(-buffer_days, (b - a).days + 1 + buffer_days)]


def daily_key(symbol: str, series: str, day: str) -> str:
    return f"{DAILY_ROOT}/{series}/{symbol}/{symbol}-{series}-{day}.zip"


def _canonical_days(keys, symbol: str, series: str) -> dict[str, str]:
    prefix = daily_key(symbol, series, "").removesuffix(".zip")
    pattern = re.compile(rf"{re.escape(prefix)}([0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}})\.zip")
    days = {}
    for key in keys:
        match = pattern.fullmatch(key)
        if match:
            days[match[1]] = key
    return days


def daily_inventory(symbols: tuple[str, ...], windows: dict[str, tuple[str, str]]) -> dict:
    days = sorted({day for start, end in windows.values() for day in day_range(start, end, buffer_days=1)})
    catalog = [(validate_symbol(symbol), series) for symbol in symbols for series in DAILY_SERIES]

    def catalog_series(item):
        symbol, series = item
        return _list_objects(f"{DAILY_ROOT}/{series}/{symbol}/{symbol}-{series}-")

    def sample(item):
        symbol, series, day, objects = item
        key = daily_key(symbol, series, day)
        archive = objects.get(key)
        if archive is None:
            status, digest = "missing archive", None
        elif key + ".CHECKSUM" not in objects:
            status, digest = "missing checksum", None
        else:
            status = "available"
            digest = _digest(_download(f"{CDN}/{key}.CHECKSUM").decode("ascii"))
        return {
            "symbol": symbol, "series": series, "day": day, "status": status,
            "url": f"{CDN}/{key}", "sha256": digest,
            "bytes": archive.size if archive else None,
            "object_last_modified_utc": archive.last_modified if archive else None,
        }

    coverage = []
    jobs = []
    with ThreadPoolExecutor(max_workers=12) as executor:
        for (symbol, series), objects in zip(catalog, executor.map(catalog_series, catalog), strict=True):
            canonical = _canonical_days(objects, symbol, series)
            archived = sorted(canonical)
            verified = {day for day, key in canonical.items() if key + ".CHECKSUM" in objects}
            coverage.append({
                "symbol": symbol, "series": series,
                "first_archive_day": archived[0] if archived else None,
                "last_archive_day": archived[-1] if archived else None,
                "archive_days": len(archived), "days_with_checksum": len(verified),
                "missing_sample_days": [day for day in days if day not in verified],
            })
            jobs.extend((symbol, series, day, objects) for day in days)
        archives = list(executor.map(sample, jobs))
    return {"windows": windows, "coverage": coverage, "archives": archives}
