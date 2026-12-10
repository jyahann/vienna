"""Measure the incremental value of funding and basis in the same Ridge model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .backtest import score
from .execution import SCENARIOS, execute_perp
from .market import HOUR_MS
from .protocol import Protocol, walk_forward_ridge
from .research_data import closing_basis, month_start
from .research_output import ResearchOutput
from .returns_experiment import forward_open_return, lagged_features, trading_weights


def run_basis(symbol, series, funding, start: str, protocol: Protocol, output: ResearchOutput) -> dict:
    hourly, minute = series["perp_hour"], series["perp_minute"]
    time = hourly.open_time_ms
    first = int(np.searchsorted(time, month_start(start)))
    price = lagged_features(hourly.returns, protocol.lags)
    rate, age = funding.features(time)
    basis = closing_basis(hourly, series["index_hour"])
    full = np.column_stack([price, rate, age, basis])
    shared = np.isfinite(full).all(axis=1)
    price[~shared] = np.nan
    designs = {
        "price": price,
        "price_funding": np.column_stack([price, rate, age]),
        "price_basis": np.column_stack([price, basis]),
        "price_funding_basis": full,
    }
    horizons = {}
    for hours in protocol.return_hours:
        horizon = f"{hours}h"
        base = Path(symbol) / "basis" / horizon
        target = forward_open_return(hourly.open_price, hours)
        grid = np.arange(first, len(time) - hours)
        scored = grid[shared[grid]]
        forecasts = {}
        for name, design in designs.items():
            predictions = np.full(len(time), np.nan)
            predictions[scored] = walk_forward_ridge(
                design, target, time + hours * HOUR_MS, time, scored, protocol,
            )
            forecasts[name] = predictions
        output.rows(base / "forecasts.csv.gz", {
            "decision_ms": time[grid], "actual": target[grid], "feature_coverage": shared[grid],
            "last_funding_rate": rate[grid], "funding_age_hours": age[grid], "perp_index_basis": basis[grid],
        } | {name: values[grid] for name, values in forecasts.items()})
        actions = grid[::hours]
        schedule = time[np.r_[actions, actions[-1] + hours]]
        weights = {name: trading_weights(values[actions], protocol.trade_threshold_bps) for name, values in forecasts.items()}
        simulation = {}
        for scenario in SCENARIOS:
            ledgers = {
                name: execute_perp(schedule, weight, hourly, minute, funding, scenario)
                for name, weight in weights.items()
            }
            simulation[scenario.name] = {
                name: output.ledger(base / scenario.name / f"{name}.csv.gz", ledger, schedule, weights[name])
                for name, ledger in ledgers.items()
            }
            if scenario.name == "minute_delay":
                for name in designs.keys() - {"price"}:
                    output.trade_comparison("basis", f"{name}_vs_price_{horizon}", symbol, ledgers[name], ledgers["price"])
        horizons[horizon] = {
            "forecast_hours": len(scored), "scheduled_hours": len(grid), "missing_feature_ms": time[grid[~shared[grid]]].tolist(),
            "forecasts": {name: score(target[scored], values[scored]) for name, values in forecasts.items()},
            "simulation": simulation,
        }
    return horizons
