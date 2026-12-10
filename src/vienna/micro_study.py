"""Run the Binance funding-window audit and preserve its data provenance."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, fields
from datetime import date, timedelta
from pathlib import Path
from urllib.error import HTTPError

import numpy as np

from .funding_windows import (
    CONTROL_OFFSET_MS, DELAYS_SECONDS, FRESH_MS, MIN_QUOTE_COVERAGE, WINDOW_MS,
    interest_metrics, paired_medians, quote_metrics, trade_metrics,
)
from .micro_data import Quotes, Trades, load_interest_day, load_quotes, load_trade_day, utc_day_start
from .micro_inventory import day_range
from .protocol import DAY_MS, source_revision
from .research_data import MINUTE_MS, load_funding_schedule


def _day(time_ms: int) -> str:
    return (date(1970, 1, 1) + timedelta(days=int(time_ms) // DAY_MS)).isoformat()


def _write_rows(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def _merge(kind, chunks):
    return kind(*(np.concatenate([getattr(chunk, field.name) for chunk in chunks]) if chunks else np.array([])
                  for field in fields(kind)))


def _one_window(symbol: str, start: str, end: str, entries: dict, cache: Path, quote_cache: Path):
    start_ms, end_ms = utc_day_start(start), utc_day_start(end) + DAY_MS
    schedule, rates, intervals, funding_archives = load_funding_schedule(
        symbol, _day(start_ms - WINDOW_MS)[:7], _day(end_ms + CONTROL_OFFSET_MS)[:7], cache,
    )
    actual = np.flatnonzero((schedule >= start_ms) & (schedule < end_ms))
    if not len(actual):
        raise ValueError(f"no settlements for {symbol} in {start} through {end}")
    skipped_controls = []
    anchors = []
    for index in actual:
        funding_ms = int(schedule[index])
        anchors.append((index, "funding", funding_ms))
        control = funding_ms + CONTROL_OFFSET_MS
        if np.any(np.abs(schedule - control) < WINDOW_MS):
            skipped_controls.append(funding_ms)
        else:
            anchors.append((index, "control", control))
    wanted = {
        minute for _, _, time in anchors
        for minute in range((time - WINDOW_MS - FRESH_MS) // MINUTE_MS, (time + WINDOW_MS) // MINUTE_MS + 1)
    }
    days = sorted({_day(minute * MINUTE_MS) for minute in wanted})
    inventories = {"trades": {}, "interest": {}, "quotes": {}}
    trade_chunks, quote_chunks, snapshots = [], [], []
    active_trade_days = set()
    for day in days:
        for series, dest in (("aggTrades", "trades"), ("metrics", "interest")):
            entry = entries.get((symbol, series, day))
            if entry is None or entry["status"] != "available":
                inventories[dest][day] = entry or {"status": "outside manifest"}
                continue
            if series == "aggTrades":
                trades, details = load_trade_day(entry, cache, wanted)
                trade_chunks.append(trades)
                active_trade_days.add(day)
            else:
                records, details = load_interest_day(entry, cache)
                snapshots.extend(records)
            inventories[dest][day] = entry | details
        if day.endswith("-01"):
            try:
                quotes, details = load_quotes(symbol, day, quote_cache, wanted)
            except HTTPError as error:
                if error.code != 404:
                    raise
                inventories["quotes"][day] = {"status": "unavailable", "url": error.url}
            else:
                quote_chunks.append(quotes)
                inventories["quotes"][day] = details
    tape = _merge(Trades, trade_chunks)
    best = _merge(Quotes, quote_chunks)
    rows = []
    pairs = {}
    for index, role, time in anchors:
        needed = day_range(_day(time - WINDOW_MS), _day(time + WINDOW_MS - 1))
        trade_coverage = set(needed).issubset(active_trade_days)
        row = {
            "symbol": symbol, "funding_ms": int(schedule[index]), "funding_rate": float(rates[index]),
            "funding_interval_hours": int(intervals[index]), "role": role, "anchor_ms": time,
            "trade_files_complete": trade_coverage,
        }
        if trade_coverage:
            row.update(trade_metrics(tape, time))
        row.update(quote_metrics(best, time))
        row.update(interest_metrics(snapshots, time))
        rows.append(row)
        pairs.setdefault(index, {})[role] = row
    return {
        "funding_events": len(actual), "controls_skipped_near_funding": skipped_controls,
        "data": inventories, "funding_archives": [asdict(item) for item in funding_archives],
        "paired_medians": paired_medians([(pair["funding"], pair["control"]) for pair in pairs.values() if "control" in pair]),
    }, rows, snapshots


def run_study(manifest_path: Path, cache: Path, quote_cache: Path, output: Path) -> None:
    content = manifest_path.read_bytes()
    manifest = json.loads(content)
    entries = {(row["symbol"], row["series"], row["day"]): row for row in manifest["archives"]}
    symbols = tuple(dict.fromkeys(row["symbol"] for row in manifest["coverage"]))
    metrics = {
        "source": source_revision(), "manifest_sha256": hashlib.sha256(content).hexdigest(),
        "design": {
            "window_ms": WINDOW_MS, "control_offset_ms": CONTROL_OFFSET_MS, "delays_seconds": DELAYS_SECONDS,
            "max_trade_wait_and_quote_age_ms": FRESH_MS, "min_quote_second_coverage": MIN_QUOTE_COVERAGE,
            "quote_clock": "Tardis collector arrival", "interest_usage": "ex-post with unknown row publication time",
            "quote_days": "public first-day-of-month samples only",
        },
        "catalog_coverage": manifest["coverage"], "windows": {},
    }
    all_rows, all_snapshots = [], []
    for name, (start, end) in manifest["windows"].items():
        window = {"dates_utc": [start, end], "symbols": {}}
        for symbol in symbols:
            print(f"Measuring {name} {symbol}", flush=True)
            summary, rows, snapshots = _one_window(symbol, start, end, entries, cache, quote_cache)
            window["symbols"][symbol] = summary
            all_rows.extend({"window": name} | row for row in rows)
            all_snapshots.extend({"window": name, "symbol": symbol} | row for row in snapshots)
        metrics["windows"][name] = window
    _write_rows(output / "events.csv", all_rows)
    _write_rows(output / "open-interest.csv", all_snapshots)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
