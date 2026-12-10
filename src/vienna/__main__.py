"""Run a historical experiment and write the Vienna report."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path

import numpy as np

from .backtest import cost_filtered_positions, score, simulate
from .forecast import walk_forward
from .market import load_candles


def main() -> None:
    if sys.argv[1:2] == ["inventory"]:
        from .inventory import main as inventory_main

        inventory_main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["research"]:
        from .research import main as research_main

        research_main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["microstructure"]:
        from .microstructure import main as microstructure_main

        microstructure_main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["carry-venues"]:
        from .venue_carry import main as venue_carry_main

        venue_carry_main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["dated"]:
        from .dated_study import main as dated_main

        dated_main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["cross-section"]:
        from .universe_study import main as cross_section_main

        cross_section_main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["maker"]:
        from .maker_study import main as maker_main

        maker_main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["margin"]:
        from .margin_study import main as margin_main

        margin_main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["prospective"]:
        from .prospective import main as prospective_main

        prospective_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Subcommands: inventory, research, microstructure, carry-venues, dated, cross-section, maker, margin, prospective",
    )
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", default="2025-01", help="first archive month (YYYY-MM)")
    parser.add_argument("--end", default="2025-12", help="last archive month (YYYY-MM)")
    parser.add_argument("--lags", type=int, default=48)
    parser.add_argument("--initial-hours", type=int, default=4320)
    parser.add_argument("--refit-hours", type=int, default=168)
    parser.add_argument("--alpha", type=float, default=25.0)
    parser.add_argument("--cost-bps", type=float, default=6.0, help="cost per side in basis points")
    parser.add_argument("--cache", type=Path, default=Path("data/binance"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        output = run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Vienna: {error}\n")
    print(f"Vienna report: {output / 'report.html'}")


def run(args: argparse.Namespace) -> Path:
    if not np.isfinite(args.cost_bps) or not 0 <= args.cost_bps < 5000:
        raise ValueError("one-way cost must be finite and between 0 and 5,000 bps")
    candles = load_candles(args.symbol, args.start, args.end, args.cache)
    returns = candles.returns
    forecasts = walk_forward(
        returns,
        lags=args.lags,
        initial_hours=args.initial_hours,
        refit_hours=args.refit_hours,
        alpha=args.alpha,
    )
    actual = returns[args.initial_hours :]
    times = [
        datetime.fromtimestamp(int(time_ms) / 1000, tz=timezone.utc).isoformat()
        for time_ms in candles.open_time_ms[args.initial_hours :]
    ]
    forecast_values = {
        "Ridge": forecasts.ridge,
        "Persistence": forecasts.persistence,
        "Zero": forecasts.zero,
    }
    positions = {
        name: cost_filtered_positions(values, args.cost_bps)
        for name, values in forecast_values.items()
    }
    positions["Always long"] = np.ones_like(actual, dtype=np.int8)
    simulations = {
        name: simulate(actual, series, args.cost_bps)
        for name, series in positions.items()
    }
    metrics = {
        "symbol": args.symbol,
        "market": "Binance USD-M perpetual futures",
        "interval": "1h",
        "archive_months": [args.start, args.end],
        "first_evaluated_hour_utc": times[0],
        "last_evaluated_hour_utc": times[-1],
        "config": {
            "lags": args.lags,
            "initial_hours": args.initial_hours,
            "refit_hours": args.refit_hours,
            "ridge_alpha": args.alpha,
            "one_way_cost_bps": args.cost_bps,
        },
        "candle_count": len(candles.open_time_ms),
        "evaluated_hours": len(actual),
        "refits": forecasts.refits,
        "forecast": {name: score(actual, values) for name, values in forecast_values.items()},
        "simulation": {name: simulation.summary() for name, simulation in simulations.items()},
        "archives": [asdict(archive) for archive in candles.archives],
    }

    output = (args.output or Path("runs") / f"{args.symbol}_{args.start}_{args.end}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        names = ["ridge", "persistence", "flat", "always_long"]
        writer.writerow(
            ["hour_open_utc", "actual_return", "ridge_forecast", "persistence_forecast"]
            + [f"{name}_{field}" for name in names for field in ("position", "net_return", "equity")]
        )
        columns = [times, actual, forecasts.ridge, forecasts.persistence]
        for simulation in simulations.values():
            columns.extend((simulation.positions, simulation.net_returns, simulation.equity))
        writer.writerows(zip(*columns, strict=True))

    # Plot end-of-day samples and both endpoints. Full hourly values are in the CSV.
    daily_closes = [index for index, time in enumerate(times) if time[11:16] == "23:00"]
    sample_indices = sorted({0, len(times) - 1, *daily_closes})
    report = {
        "metrics": metrics,
        "dates": [times[index] for index in sample_indices],
        "equity": {
            name: simulation.equity[sample_indices].tolist()
            for name, simulation in simulations.items()
        },
    }
    template = files("vienna").joinpath("report.html").read_text(encoding="utf-8")
    report_json = json.dumps(report, allow_nan=False).replace("<", r"\u003c")
    (output / "report.html").write_text(
        template.replace("__VIENNA_REPORT_JSON__", report_json), encoding="utf-8"
    )
    return output


if __name__ == "__main__":
    main()
