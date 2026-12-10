"""Run matched margin scenarios on verified Binance USDⓈ-M observations."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from .inventory import DEFAULT_SYMBOLS
from .margin_data import days_between, minute_bars, settlements
from .margin_replay import BRACKET_LIMIT, COLLATERAL, FEE_BPS, LEVERAGES, MAINTENANCE_RATES, MODES, RESERVES, Position, replay
from .market import inclusive_months
from .micro_data import utc_day_start
from .protocol import DAY_MS, source_revision
from .research_data import MINUTE_MS

WINDOWS = {
    "july_to_november_2026": ("2026-07-01", "2026-11-30", True),
    "october_2025_stress": ("2025-10-10", "2025-10-11", True),
    "december_2026_stress": ("2026-12-04", "2026-12-06", False),
}
ENTRY_MINUTE = 5
EXIT_MINUTE = 23 * 60 + 55


def _symbol_job(job: tuple[Path, str]) -> tuple[list, list, list]:
    cache, symbol = job
    exposures, payments, evidence = [], [], []
    for window, (first, last, archived) in WINDOWS.items():
        days = days_between(first, last)
        periods = inclusive_months(first[:7], last[:7]) if archived else days
        samples = {(kind, period): minute_bars(symbol, kind, period, cache)
                   for kind, period in product(("mark", "trade"), periods)}
        events, funding_sources = settlements(symbol, first, last, cache, archived=archived)
        evidence.append({
            "symbol": symbol, "window": window, "days": len(days), "funding_events": len(events),
            "funding_verified_against_archive": archived, "funding": [asdict(item) for item in funding_sources],
            "prices": [{"kind": kind, "period": period, "minutes": len(bars.prices)} | asdict(bars.archive)
                       for (kind, period), bars in samples.items()],
        })
        for day in days:
            day_start = utc_day_start(day)
            period = day[:7] if archived else day
            prices = []
            for kind in ("mark", "trade"):
                series = samples[kind, period]
                offset = (day_start - series.first_ms) // MINUTE_MS
                prices.append(series.prices[offset + ENTRY_MINUTE:offset + EXIT_MINUTE + 1])
            mark, trade = prices
            if len(mark) != EXIT_MINUTE - ENTRY_MINUTE + 1 or len(mark) != len(trade):
                raise ValueError(f"missing replay bars for {symbol} {day}")
            events_for_day = [event for event in events if day_start <= event.time_ms < day_start + DAY_MS]
            entry_ms = day_start + ENTRY_MINUTE * MINUTE_MS
            exit_ms = day_start + EXIT_MINUTE * MINUTE_MS
            common = {"window": window, "symbol": symbol, "day_utc": day, "entry_ms": entry_ms, "scheduled_exit_ms": exit_ms,
                      "entry_trade_price": float(trade[0, 0]), "scheduled_exit_trade_price": float(trade[-1, 0])}
            for direction, leverage, reserve, rate, mode in product((1, -1), LEVERAGES, RESERVES, MAINTENANCE_RATES, MODES):
                position = Position(direction, leverage, reserve, rate, float(trade[0, 0]))
                key = common | {"side": "long" if direction == 1 else "short", "leverage": leverage, "free_reserve_usdt": reserve,
                                "maintenance_rate": rate, "mode": mode.name, "signed_quantity": position.quantity}
                outcome = replay(entry_ms, mark, trade, events_for_day, position, mode)
                breach = outcome.breach
                exposures.append(key | {"liquidated": breach is not None,
                                        "funding_usdt": sum(event.paid_to_wallet_usdt for event in outcome.funding)} |
                                 ({f"trigger_{name}": value for name, value in asdict(breach).items()} if breach else {}) |
                                 {name: value for name, value in vars(outcome).items() if name not in {"funding", "breach"}})
                payments.extend(key | asdict(event) for event in outcome.funding)
        print(f"Replayed {symbol} across {window} ({len(days)} days)", flush=True)
    return evidence, exposures, payments


def _summary(exposures: list[dict]) -> list[dict]:
    fields = ("window", "symbol", "day_utc", "side", "leverage", "free_reserve_usdt", "maintenance_rate")
    matched = defaultdict(dict)
    for row in exposures:
        matched[tuple(row[key] for key in fields)][row["mode"]] = row
    groups = defaultdict(list)
    for (window, symbol, _, _, leverage, reserve, rate), variants in matched.items():
        groups[window, "ALL", leverage, reserve, rate].append(variants)
        groups[window, symbol, leverage, reserve, rate].append(variants)
    rows = []
    for (window, symbol, leverage, reserve, rate), cohort in sorted(groups.items()):
        baseline = [item["mark_ohlc"] for item in cohort]
        liquidated = [row for row in baseline if row["liquidated"]]
        comparisons = {}
        for mode in MODES[1:]:
            averted = added = changed_minute = 0
            for main, alternatives in zip(baseline, cohort, strict=True):
                other = alternatives[mode.name]
                averted += main["liquidated"] and not other["liquidated"]
                added += other["liquidated"] and not main["liquidated"]
                changed_minute += (main["liquidated"] and other["liquidated"] and
                                   main["trigger_minute_ms"] != other["trigger_minute_ms"])
            comparisons[mode.name] = {"misses_primary_liquidations": averted, "adds_liquidations": added,
                                       "different_trigger_minute": changed_minute}
        rows.append({"window": window, "symbol": symbol, "leverage": leverage, "free_reserve_usdt": reserve,
                     "maintenance_rate": rate, "positions": len(baseline), "liquidations": len(liquidated),
                     "long_liquidations": sum(row["side"] == "long" for row in liquidated),
                     "short_liquidations": sum(row["side"] == "short" for row in liquidated),
                     "liquidations_with_profitable_no_liquidation_terminal": sum(
                         row["terminal_without_liquidation_usdt"] > 0 for row in liquidated),
                     "mean_pnl_usdt": fmean(row["pnl_usdt"] for row in baseline),
                     "mean_terminal_without_liquidation_usdt": fmean(row["terminal_without_liquidation_usdt"] for row in baseline),
                     "comparisons": comparisons})
    return rows


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def run(cache: Path, output: Path, workers: int) -> None:
    sources, exposures, payments = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for source, paths, funding in pool.map(_symbol_job, product((cache,), DEFAULT_SYMBOLS)):
            sources.extend(source)
            exposures.extend(paths)
            payments.extend(funding)
    _csv(output / "positions.csv", exposures)
    _csv(output / "funding.csv", payments)
    metrics = {
        "source": source_revision(), "windows_utc_inclusive": WINDOWS, "entry_minute_utc": ENTRY_MINUTE,
        "exit_minute_utc": EXIT_MINUTE, "symbols": DEFAULT_SYMBOLS, "initial_isolated_usdt": COLLATERAL,
        "fee_bps_per_side": FEE_BPS, "maintenance_first_bracket_usdt": BRACKET_LIMIT,
        "maintenance_rates": MAINTENANCE_RATES, "maintenance_second_bracket_rate_multiple": 2,
        "leverages": LEVERAGES, "free_reserves": RESERVES, "modes": [asdict(mode) for mode in MODES],
        "sources": sources, "summaries": _summary(exposures),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vienna margin", description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/binance"))
    parser.add_argument("--output", type=Path, default=Path("runs/margin"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args(argv)
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".vienna-margin-") as temp:
            output = Path(temp) / "results"
            output.mkdir()
            run(args.cache, output, args.workers)
            output.rename(destination)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"Vienna margin: {error}\n")
    print(destination)
