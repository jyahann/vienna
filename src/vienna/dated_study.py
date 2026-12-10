"""Run the daily CL and VX research windows with explicit futures rolls."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .dated_backtest import DatedProtocol, STRATEGIES, signals, simulate_dated, summarize_dated
from .dated_data import WTI_CUTOFF, DatedMarket, load_cl, load_vx
from .protocol import Protocol, source_revision
from .research_output import ResearchOutput

HISTORY_START = date(2016, 1, 4)
END_DATES = {"CL": WTI_CUTOFF, "VX": date(2026, 11, 30)}
COMMON_WINDOWS = {
    "2017_2019": (date(2017, 1, 1), date(2019, 12, 31)),
    "2020_2024": (date(2020, 1, 1), WTI_CUTOFF),
}


def _csv(path: Path, rows: list[dict], headers: tuple[str, ...] = ()) -> None:
    fields = headers or tuple(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _market_study(market: DatedMarket, destination: Path, output: ResearchOutput, protocol: DatedProtocol) -> dict:
    root = destination / market.symbol
    root.mkdir()
    days = market.sessions
    _csv(root / "contracts.csv", [asdict(value) for value in sorted(market.contracts.values(), key=lambda value: value.expires)])
    _csv(root / "sessions.csv", [
        {"trade_date": day, "available_contracts": len(market.settlement[day]), "exchange_timezone": market.timezone}
        for day in days
    ])
    windows = COMMON_WINDOWS.copy()
    if market.symbol == "VX":
        windows["2024_2026_vx"] = (date(2024, 4, 8), END_DATES["VX"])
    outcomes = {}
    for name, (start, end) in windows.items():
        print(f"Simulating {market.symbol} {name}", flush=True)
        folder = root / name
        folder.mkdir()
        plans = signals(market, start, end, protocol)
        _csv(folder / "signals.csv", [asdict(plan) for plan in plans])
        result = {"first_fill": plans[0].execute_on, "final_fill": plans[-1].execute_on, "sessions": len(plans), "scenarios": {}}
        for ticks in protocol.execution_ticks:
            scenario = folder / f"{ticks}_tick"
            scenario.mkdir()
            daily, summary = {}, {}
            for strategy in STRATEGIES:
                ledger, fills = simulate_dated(market, plans, strategy, protocol, ticks)
                daily[strategy] = np.array([row["return"] for row in ledger])
                summary[strategy] = summarize_dated(ledger, protocol.initial_equity)
                ledger_rows = [row | {"positions": json.dumps(row["positions"], sort_keys=True)} for row in ledger]
                _csv(scenario / f"{strategy}-ledger.csv", ledger_rows)
                _csv(scenario / f"{strategy}-fills.csv", fills, (
                    "known_on", "trade_date", "contract", "quantity_change", "settlement_reference",
                    "commission", "execution_cost", "reason",
                ))
            if ticks == protocol.execution_ticks[0]:
                day_numbers = np.array([(plan.execute_on - date(1970, 1, 1)).days for plan in plans])
                for strategy, benchmark in (
                    ("trend", "long_front"), ("curve_carry", "long_front"), ("long_near_short_next", "flat"),
                ):
                    output.comparison(f"{market.symbol}_{name}", f"{strategy}_vs_{benchmark}", market.symbol,
                                      day_numbers, daily[strategy] - daily[benchmark])
            result["scenarios"][f"{ticks}_tick"] = summary
        outcomes[name] = result
    return {
        "exchange": market.exchange, "exchange_timezone": market.timezone,
        "regular_settlement_local": market.regular_settlement_local,
        "multiplier_usd_per_point": market.multiplier, "minimum_tick_points": market.tick_points,
        "sizing_floor_points": market.sizing_floor_points,
        "first_session": days[0], "last_session": days[-1], "sessions": len(days),
        "contracts": len(market.contracts),
        "excluded_carried_holidays": market.carried_holidays,
        "negative_settlement_count": sum(price < 0 for panel in market.settlement.values() for price in panel.values()),
        "source_snapshots": [asdict(archive) for archive in market.archives],
        "windows": outcomes,
    }


def run_study(symbols: tuple[str, ...], cache: Path, directory: Path) -> None:
    protocol = DatedProtocol()
    stats = Protocol()
    output = ResearchOutput(directory, stats)
    market_loaders = {"CL": load_cl, "VX": load_vx}
    results = {
        "source": source_revision(),
        "protocol": asdict(protocol),
        "paired_statistics": {"block_sessions": stats.bootstrap_days, "draws": stats.bootstrap_draws, "seed": stats.seed},
        "markets": {},
    }
    for symbol in symbols:
        print(f"Loading dated {symbol}", flush=True)
        market = market_loaders[symbol](HISTORY_START, END_DATES[symbol], cache)
        results["markets"][symbol] = _market_study(market, directory, output, protocol)
    results["comparisons"] = output.statistics()
    (directory / "metrics.json").write_text(json.dumps(results, indent=2, default=date.isoformat, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vienna dated", description=__doc__)
    parser.add_argument("--markets", nargs="+", choices=tuple(END_DATES), default=tuple(END_DATES))
    parser.add_argument("--cache", type=Path, default=Path("data/dated"))
    parser.add_argument("--output", type=Path, default=Path("runs/dated-futures"))
    args = parser.parse_args(argv)
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".vienna-dated-") as temporary:
            working = Path(temporary) / "results"
            working.mkdir()
            run_study(tuple(dict.fromkeys(args.markets)), args.cache, working)
            working.rename(destination)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Vienna dated: {error}\n")
    print(destination)
