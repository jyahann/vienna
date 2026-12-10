"""Run the first-pass Vienna research suite and export reproducible results."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .basis_experiment import run_basis
from .carry_experiment import CARRY_EXIT_BASIS_SHOCK_BPS, run_carry
from .execution import SCENARIOS
from .inventory import DEFAULT_SYMBOLS
from .market import inclusive_months
from .protocol import WINDOWS, Protocol, source_revision
from .research_data import inventory_hashes, load_funding, load_series, month_start
from .research_output import ResearchOutput
from .returns_experiment import run_returns
from .volatility_experiment import run_volatility


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vienna research", description=__doc__)
    parser.add_argument("--phase", choices=WINDOWS, default="validation")
    parser.add_argument("--start", help="override the evaluation start month, with --end")
    parser.add_argument("--end", help="override the evaluation end month, with --start")
    parser.add_argument("--train-start", default=Protocol.train_start)
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--inventory", type=Path, default=Path("runs/inventory.json"))
    parser.add_argument("--cache", type=Path, default=Path("data/binance"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if bool(args.start) != bool(args.end):
        parser.error("provide both --start and --end to override the phase")
    if args.start and args.output is None:
        parser.error("provide --output for a custom window")
    start, end = (args.start, args.end) if args.start else WINDOWS[args.phase]
    destination = (args.output or Path("runs") / f"research-{args.phase}").resolve()
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    try:
        inclusive_months(start, end)
        if month_start(args.train_start) >= month_start(start):
            raise ValueError("training history must start before the evaluation window")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".vienna-") as temporary:
            working = Path(temporary) / "results"
            working.mkdir()
            run(args, start, end, working)
            working.rename(destination)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Vienna research: {error}\n")
    print(destination)


def run(args: argparse.Namespace, start: str, end: str, working: Path) -> None:
    protocol = Protocol(train_start=args.train_start)
    hashes = inventory_hashes(args.inventory)
    output = ResearchOutput(working, protocol)
    results = {
        "phase": args.phase if not args.start else "custom",
        "evaluation_months": [start, end],
        "protocol": asdict(protocol),
        "source": source_revision(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scenarios": [asdict(scenario) for scenario in SCENARIOS],
        "carry_stress": {"extra_spot_delay_minutes": 1, "all_realized_funding_negative": True,
                         "terminal_perp_price_increase_bps": CARRY_EXIT_BASIS_SHOCK_BPS},
        "inventory_sha256": hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
        "symbols": {},
    }
    for symbol in dict.fromkeys(args.symbols):
        print(f"Loading {symbol} inputs", flush=True)
        series = {
            name: load_series(symbol, name, protocol.train_start, end, args.cache, hashes)
            for name in ("perp_hour", "mark_hour", "index_hour", "spot_hour")
        }
        series["perp_minute"] = load_series(
            symbol, "perp_minute", start, end, args.cache, hashes, minute_offsets=(1,),
        )
        series["spot_minute"] = load_series(
            symbol, "spot_minute", start, end, args.cache, hashes, minute_offsets=(1, 2),
        )
        funding = load_funding(symbol, protocol.train_start, end, args.cache, series["mark_hour"], hashes)
        asset = {
            "coverage": {
                name: {
                    "rows": len(candles.open_time_ms),
                    "first_ms": int(candles.open_time_ms[0]),
                    "last_ms": int(candles.open_time_ms[-1]),
                    "missing_ms": candles.open_time_ms[~np.isfinite(candles.close_price)].tolist(),
                    "archives": [asdict(item) for item in candles.archives],
                } for name, candles in series.items()
            },
            "funding": funding.coverage() | {
                "archives": [asdict(item) for item in funding.archives],
                "settlement_marks_snapshot": asdict(funding.api_snapshot) if funding.api_snapshot else None,
            },
            "returns": run_returns(symbol, series, funding, start, protocol, output),
            "volatility": run_volatility(symbol, series, funding, start, protocol, output),
            "basis": run_basis(symbol, series, funding, start, protocol, output),
            "carry": run_carry(symbol, series, funding, start, protocol, output),
        }
        results["symbols"][symbol] = asset
        print(f"Finished {symbol}", flush=True)
    results["comparisons"] = output.statistics()
    (working / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
