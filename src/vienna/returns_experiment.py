"""Walk-forward return forecasts and continuous-position trading controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .backtest import score
from .execution import SCENARIOS, execute_perp
from .market import HOUR_MS
from .protocol import Protocol, walk_forward_ridge
from .research_data import month_start
from .research_output import ResearchOutput


def lagged_features(values: np.ndarray, lags: int) -> np.ndarray:
    if len(values) <= lags:
        raise ValueError("price history must exceed the lag window")
    windows = sliding_window_view(values, lags + 1)
    return np.vstack([np.full((lags, lags), np.nan), windows[:, :-1]])


def trailing_trend(close: np.ndarray, hours: int = 24) -> np.ndarray:
    return np.r_[np.full(hours + 1, np.nan), close[hours:-1] / close[:-hours - 1] - 1]


def trading_weights(forecast: np.ndarray, threshold_bps: float) -> np.ndarray:
    return np.where(np.abs(forecast) * 10_000 > threshold_bps, np.sign(forecast), 0.0)


def forward_open_return(prices: np.ndarray, hours: int) -> np.ndarray:
    return np.r_[prices[hours:] / prices[:-hours] - 1, np.full(hours, np.nan)]


def run_returns(symbol, series, funding, start: str, protocol: Protocol, output: ResearchOutput) -> dict:
    hourly, minute = series["perp_hour"], series["perp_minute"]
    time = hourly.open_time_ms
    first = int(np.searchsorted(time, month_start(start)))
    features = lagged_features(hourly.returns, protocol.lags)
    trend = trailing_trend(hourly.close_price)
    horizons = {}
    for hours in protocol.return_hours:
        target = forward_open_return(hourly.open_price, hours)
        decisions = np.arange(first, len(time) - hours)
        if not np.isfinite(target[decisions]).all():
            raise ValueError(f"{symbol}: incomplete evaluation return labels")
        last = features[decisions, -1]
        forecasts = {
            "zero": np.zeros(len(decisions)),
            "persistence": last,
            "reversal": -last,
            "trend": trend[decisions] * hours / 24,
            "ridge": walk_forward_ridge(features, target, time + hours * HOUR_MS, time, decisions, protocol),
        }
        realized = target[decisions]
        horizon = f"{hours}h"
        base = Path(symbol) / "returns" / horizon
        output.rows(base / "forecasts.csv.gz", {"decision_ms": time[decisions], "actual": realized} | forecasts)
        summary = {
            name: score(realized, forecast) | {"active_fraction": float(np.mean(forecast != 0))}
            for name, forecast in forecasts.items()
        }
        # Forecasts are hourly. Trading uses non-overlapping holding intervals.
        actions = decisions[::hours]
        schedule = time[np.r_[actions, actions[-1] + hours]]
        weights = {
            name: trading_weights(prediction[::hours], protocol.trade_threshold_bps)
            for name, prediction in forecasts.items() if name != "zero"
        } | {"flat": np.zeros(len(actions)), "long": np.ones(len(actions))}
        simulations = {}
        for scenario in SCENARIOS:
            ledgers = {
                name: execute_perp(schedule, weight, hourly, minute, funding, scenario)
                for name, weight in weights.items()
            }
            simulations[scenario.name] = {
                name: output.ledger(base / scenario.name / f"{name}.csv.gz", ledger, schedule, weights[name])
                for name, ledger in ledgers.items()
            }
            if scenario.name == "minute_delay":
                output.trade_comparison("returns", f"ridge_vs_reversal_{horizon}", symbol, ledgers["ridge"], ledgers["reversal"])
        horizons[horizon] = {
            "forecast_hours": len(decisions), "rebalance_slots": len(actions),
            "forecasts": summary, "simulation": simulations,
        }
    return horizons
