"""Read dated VIX futures and reconstruct WTI contract keys from EIA ranks."""

from __future__ import annotations

import calendar
import csv
import hashlib
import json
import math
import re
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode

from .market import Archive, _download, _write_atomic

MONTH_CODES = "FGHJKMNQUVXZ"
WTI_CUTOFF = date(2024, 4, 5)
EIA_ROOT = "https://api.eia.gov/v2/petroleum/pri"
CBOE_ROOT = "https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX"


@dataclass(frozen=True)
class Contract:
    key: str
    delivery_month: str
    expires: date
    expiry_source: str


@dataclass(frozen=True)
class DatedMarket:
    symbol: str
    exchange: str
    timezone: str
    regular_settlement_local: str
    multiplier: int
    tick_points: float
    sizing_floor_points: float
    contracts: dict[str, Contract]
    settlement: dict[date, dict[str, float]]
    archives: tuple[Archive, ...]

    @property
    def sessions(self) -> list[date]:
        return sorted(self.settlement)


def month_offset(value: date, offset: int = 0) -> date:
    ordinal = value.year * 12 + value.month - 1 + offset
    year, month = divmod(ordinal, 12)
    return date(year, month + 1, 1)


def _snapshot(url: str, path: Path) -> tuple[bytes, Archive]:
    if not path.is_file():
        content = _download(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, content, replace=False)
    content = path.read_bytes()
    return content, Archive(url, hashlib.sha256(content).hexdigest())


def _eia(route: str, series: str, start: date, end: date, cache: Path) -> tuple[dict[date, float], Archive]:
    query = urlencode([
        ("api_key", "DEMO_KEY"), ("frequency", "daily"), ("data[0]", "value"),
        ("facets[series][]", series), ("start", start.isoformat()), ("end", end.isoformat()),
        ("sort[0][column]", "period"), ("sort[0][direction]", "asc"), ("length", "5000"),
    ])
    url = f"{EIA_ROOT}/{route}/data/?{query}"
    content, archive = _snapshot(url, cache / "eia" / f"{series}-{start}-{end}.json")
    response = json.loads(content)["response"]
    rows = response["data"]
    if len(rows) != int(response["total"]):
        raise ValueError(f"EIA {series}: query needs pagination or a shorter date range")
    values = {}
    for row in rows:
        day, value = date.fromisoformat(row["period"]), float(row["value"])
        if row["series"] != series or day in values or not start <= day <= end or not math.isfinite(value):
            raise ValueError(f"EIA {series}: invalid or duplicate price on {day}")
        values[day] = value
    if not values:
        raise ValueError(f"EIA {series}: empty price history")
    return values, archive


def cl_expiry(delivery: date, sessions: list[date]) -> date:
    """Three business days before the 25th or its preceding business day."""
    anchor = month_offset(delivery, -1).replace(day=25)
    anchor_index = bisect_right(sessions, anchor) - 1
    if anchor_index < 3 or anchor > sessions[-1]:
        raise ValueError(f"settlement calendar does not cover CL maturity {delivery:%Y-%m}")
    return sessions[anchor_index - 3]


def load_cl(start: date, end: date, cache: Path) -> DatedMarket:
    if start < date(2014, 1, 1) or end > WTI_CUTOFF or start > end:
        raise ValueError(f"CL research supports dates from 2014-01-01 through {WTI_CUTOFF}")
    history_start = month_offset(start, -1)
    ranked = [_eia("fut", f"RCLC{rank}", history_start, end, cache) for rank in range(1, 5)]
    settle_days = sorted(ranked[0][0])
    if any(set(values) != set(settle_days) for values, _ in ranked):
        raise ValueError("EIA CL ranks have different settlement calendars")
    spot_dates, spot_archive = _eia("spt", "RWTC", end + timedelta(days=1), month_offset(end, 5), cache)
    calendar_days = settle_days + sorted(spot_dates)
    prices = {}
    contracts = {}
    for day in settle_days:
        if day < start:
            continue
        first = month_offset(day, 1)
        if day > cl_expiry(first, calendar_days):
            first = month_offset(first, 1)
        current = {}
        for rank, (values, _) in enumerate(ranked):
            delivery = month_offset(first, rank)
            key = f"CL{MONTH_CODES[delivery.month - 1]}{delivery.year}"
            if key not in contracts:
                expiry = cl_expiry(delivery, calendar_days)
                anchor = month_offset(delivery, -1).replace(day=25)
                if expiry <= end < anchor:
                    raise ValueError(f"CL roll boundary for {key} needs an independently covered settlement calendar")
                method = "EIA settlement-session calendar" if anchor <= end else "EIA WTI spot-session proxy after selected cutoff"
                contracts[key] = Contract(key, delivery.strftime("%Y-%m"), expiry, method)
            current[key] = values[day]
        prices[day] = current
    return DatedMarket("CL", "NYMEX", "America/New_York", "14:30", 1000, 0.01, 20.0,
                       contracts, prices, tuple(source for _, source in ranked) + (spot_archive,))


def vx_nominal_expiry(delivery: date) -> date:
    following = month_offset(delivery, 1)
    first_friday = following + timedelta(days=(calendar.FRIDAY - following.weekday()) % 7)
    return first_friday + timedelta(days=14 - 30)


def _vx_contract(delivery: date, end: date, cache: Path) -> tuple[Contract, dict[date, float], Archive]:
    nominal = vx_nominal_expiry(delivery)
    # A holiday can move expiry earlier. The official file's monthly label
    # distinguishes the correct expiration from a nearby weekly contract.
    expected = re.compile(rf"{MONTH_CODES[delivery.month - 1]}\s*\({calendar.month_abbr[delivery.month]} {delivery.year}\)")
    for offset in range(4):
        expiry = nominal - timedelta(days=offset)
        if expiry.weekday() >= calendar.SATURDAY:
            continue
        url = f"{CBOE_ROOT}/VX_{expiry}.csv"
        try:
            content, archive = _snapshot(url, cache / "cboe" / f"VX_{expiry}.csv")
        except HTTPError as error:
            # The public CDN returns an S3 AccessDenied document for missing
            # dates, including nominal Wednesdays shifted by a holiday.
            if error.code == 404 or (error.code == 403 and b"<Code>AccessDenied</Code>" in error.read(512)):
                continue
            raise
        reader = csv.DictReader(StringIO(content.decode("utf-8-sig")))
        if not {"Trade Date", "Futures", "Settle"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"unexpected Cboe settlement schema for {expiry}")
        rows = [row for row in reader if row.get("Trade Date")]
        if not rows or not all(expected.fullmatch(row["Futures"].strip()) for row in rows):
            continue
        values = {}
        for row in rows:
            day = date.fromisoformat(row["Trade Date"])
            if not row["Settle"].strip():
                continue
            value = float(row["Settle"])
            if day in values or day > expiry or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid or duplicate VX settlement on {day} for {expiry}")
            if day <= end:
                values[day] = value
        key = f"VX{MONTH_CODES[delivery.month - 1]}{delivery.year}"
        return Contract(key, delivery.strftime("%Y-%m"), expiry, "Cboe monthly settlement file"), values, archive
    raise ValueError(f"monthly Cboe VX settlement file unavailable for {delivery:%Y-%m}")


def load_vx(start: date, end: date, cache: Path) -> DatedMarket:
    if start < date(2014, 1, 1) or start > end:
        raise ValueError("VX research supports dates from 2014-01-01")
    first = month_offset(start)
    final = month_offset(end, 2)
    count = (final.year - first.year) * 12 + final.month - first.month + 1
    months = [month_offset(first, offset) for offset in range(count)]
    contracts, prices, archives = {}, {}, []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for contract, rows, source in pool.map(lambda month: _vx_contract(month, end, cache), months):
            contracts[contract.key] = contract
            archives.append(source)
            for day, price in rows.items():
                if start <= day:
                    prices.setdefault(day, {})[contract.key] = price
    return DatedMarket("VX", "CFE", "America/Chicago", "15:00", 1000, 0.05, 10.0,
                       contracts, prices, tuple(archives))
