"""Compare the same spot–perp carry rules on Binance and Bybit."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bybit_data import load_bybit_carry
from .carry_experiment import CARRY_EXIT_BASIS_SHOCK_BPS, carry_executions, carry_signals
from .execution import SCENARIOS
from .inventory import DEFAULT_SYMBOLS
from .market import HOUR_MS, inclusive_months
from .protocol import DAY_MS, Protocol, source_revision
from .research_data import MINUTE_MS, inventory_hashes, load_funding, load_series, month_start
from .research_output import ResearchOutput

COMPARISON_WINDOWS = {
    "q4_2025": ("2025-10", "2025-12"),
    "sep_nov_2026": ("2026-09", "2026-11"),
}


def _schedule(start: str, end: str) -> np.ndarray:
    inclusive_months(start, end)
    month = datetime.strptime(end, "%Y-%m").replace(tzinfo=timezone.utc)
    following = (month + timedelta(days=32)).replace(day=1)
    if following > datetime.now(timezone.utc):
        raise ValueError("venue comparison requires complete UTC months")
    stop = int(following.timestamp() * 1000)
    return np.r_[np.arange(month_start(start), stop, DAY_MS, dtype=np.int64), stop - HOUR_MS]


def _binance(symbol, start, end, schedule, cache, hashes):
    earlier = datetime.fromtimestamp((int(schedule[0]) - DAY_MS) / 1000, timezone.utc).strftime("%Y-%m")
    mark = load_series(symbol, "mark_hour", earlier, end, cache, hashes)
    funding = load_funding(symbol, earlier, end, cache, mark, hashes)
    prices = {
        name: load_series(symbol, name, start, end, cache, hashes, minute_offsets=offsets)
        for name, offsets in (("perp_hour", ()), ("spot_hour", ()), ("perp_minute", (1,)), ("spot_minute", (1, 2)))
    }
    metadata = {
        "prices": {name: [asdict(archive) for archive in value.archives] for name, value in prices.items()},
        "mark_archives": [asdict(archive) for archive in mark.archives],
        "settlement_mark_snapshot": asdict(funding.api_snapshot) if funding.api_snapshot else None,
        "source": "Binance USDⓈ-M linear perpetual and Binance spot",
    }
    return prices, funding, metadata


def _bybit(symbol, schedule, cache):
    data = load_bybit_carry(symbol, schedule, cache)
    prices = {
        f"{leg}_{kind}": data.candles[leg]
        for leg in ("perp", "spot") for kind in ("hour", "minute")
    }
    metadata = {
        "prices": {name: [asdict(archive) for archive in value.archives] for name, value in data.candles.items()},
        "mark_archives": [asdict(archive) for archive in data.mark_archives],
        "instruments": data.instruments,
        "source": "Bybit V5 USDT-settled linear perpetual and Bybit spot",
    }
    return prices, data.funding, metadata


def _simulate(output, window, venue, symbol, prices, funding, schedule, protocol):
    name = Path(window) / venue / symbol
    rate, rules = carry_signals(schedule, funding)
    output.rows(name / "signals.csv.gz", {
        "decision_ms": schedule[:-1], "last_funding_rate": rate, "positive_funding": rules["positive_funding"],
    })
    selected = (funding.time_ms >= schedule[0]) & (funding.time_ms <= schedule[-1] + 2 * MINUTE_MS)
    timestamps = funding.time_ms[selected]
    if len(timestamps) < 2:
        raise ValueError(f"{venue} {symbol}: insufficient funding within the common window")
    output.rows(name / "funding.csv.gz", {
        "settlement_ms": timestamps, "funding_rate": funding.rate[selected],
        "mark_price": funding.mark[selected], "mark_observed": funding.mark_observed[selected],
    })
    uses_proxy = selected & ~funding.mark_observed
    coverage = {
        "events": len(timestamps),
        "observed_settlement_marks": int(funding.mark_observed[selected].sum()),
        "proxy_marks": int(uses_proxy.sum()),
        "max_gap_hours": float(np.max(np.diff(timestamps)) / HOUR_MS),
        "max_proxy_age_ms": int(np.max(funding.proxy_age_ms[uses_proxy])) if np.any(uses_proxy) else None,
        "sources": [asdict(archive) for archive in funding.archives],
        "api_error": funding.api_error,
    }
    metrics = {}
    baseline = None
    for scenario, weights, ledgers in carry_executions(prices, funding, schedule, rules, protocol.carry_gross_weight):
        metrics[scenario] = {
            strategy: output.ledger(name / scenario / f"{strategy}.csv.gz", ledger, schedule, weights[strategy])
            for strategy, ledger in ledgers.items()
        }
        if scenario == "minute_delay":
            baseline = ledgers
    assert baseline is not None
    return {"funding": coverage, "results": metrics}, baseline, rules["positive_funding"]


def run_study(args, windows, directory: Path) -> None:
    protocol = Protocol()
    output = ResearchOutput(directory, protocol)
    hashes = inventory_hashes(args.binance_inventory)
    result = {
        "source": source_revision(),
        "binance_inventory_sha256": hashlib.sha256(args.binance_inventory.read_bytes()).hexdigest(),
        "gross_weight": protocol.carry_gross_weight,
        "scenarios": [asdict(scenario) for scenario in SCENARIOS],
        "carry_stress": {"extra_spot_delay_minutes": 1, "negative_realized_funding": True,
                         "terminal_perp_price_increase_bps": CARRY_EXIT_BASIS_SHOCK_BPS},
        "paired_comparison": {"block_days": protocol.bootstrap_days, "draws": protocol.bootstrap_draws, "seed": protocol.seed},
        "windows": {},
    }
    for window, (start, end) in windows.items():
        schedule = _schedule(start, end)
        assets = {}
        for symbol in dict.fromkeys(args.symbols):
            print(f"Comparing {window} {symbol}", flush=True)
            venues, ledgers, signals = {}, {}, {}
            for venue, (prices, funding, metadata) in (
                ("binance", _binance(symbol, start, end, schedule, args.binance_cache, hashes)),
                ("bybit", _bybit(symbol, schedule, args.bybit_cache)),
            ):
                study, ledgers[venue], signals[venue] = _simulate(output, window, venue, symbol, prices, funding, schedule, protocol)
                venues[venue] = study | {"data": metadata}
                output.trade_comparison(
                    f"{window}_timing", f"{venue}_positive_vs_hedged", symbol,
                    ledgers[venue]["positive_funding"], ledgers[venue]["always_hedged"],
                )
            for strategy in ("positive_funding", "always_hedged"):
                output.trade_comparison(
                    f"{window}_venue", f"bybit_vs_binance_{strategy}", symbol,
                    ledgers["bybit"][strategy], ledgers["binance"][strategy],
                )
            assets[symbol] = {"venues": venues, "signal_disagreement_days": int(np.sum(signals["binance"] != signals["bybit"]))}
        result["windows"][window] = {"months_utc": [start, end], "decisions": len(schedule) - 1, "symbols": assets}
    result["comparisons"] = output.statistics()
    (directory / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vienna carry-venues", description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--start", help="first evaluation month, with --end")
    parser.add_argument("--end", help="last evaluation month, with --start")
    parser.add_argument("--binance-inventory", type=Path, default=Path("runs/inventory.json"))
    parser.add_argument("--binance-cache", type=Path, default=Path("data/binance"))
    parser.add_argument("--bybit-cache", type=Path, default=Path("data/bybit"))
    parser.add_argument("--output", type=Path, default=Path("runs/carry-venues"))
    args = parser.parse_args(argv)
    if bool(args.start) != bool(args.end):
        parser.error("provide both --start and --end for a custom window")
    windows = {"custom": (args.start, args.end)} if args.start else COMPARISON_WINDOWS
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".vienna-venues-") as temporary:
            working = Path(temporary) / "results"
            working.mkdir()
            run_study(args, windows, working)
            working.rename(destination)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Vienna carry-venues: {error}\n")
    print(destination)
