"""Test funding and basis in realized variance forecasts and position sizing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .execution import SCENARIOS, execute_perp
from .market import HOUR_MS
from .protocol import DAY_MS, Protocol, walk_forward_ridge
from .research_data import closing_basis, month_start
from .research_output import ResearchOutput
from .returns_experiment import trailing_trend

VARIANCE_FLOOR = 1e-12


def window_variance(squared: np.ndarray, hours: int) -> np.ndarray:
    """Realized variance per 24 hours in each complete forward window."""
    finite = np.isfinite(squared)
    total = np.r_[0.0, np.cumsum(np.where(finite, squared, 0))]
    missing = np.r_[0, np.cumsum(~finite)]
    variance = (total[hours:] - total[:-hours]) * 24 / hours
    variance[missing[hours:] != missing[:-hours]] = np.nan
    return variance


def _qlike(realized: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    ratio = np.maximum(realized, VARIANCE_FLOOR) / np.maximum(forecast, VARIANCE_FLOOR)
    return ratio - np.log(ratio) - 1


def har_inputs(close_prices: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    squared = np.r_[np.nan, np.diff(np.log(close_prices)) ** 2]
    lagged = [np.r_[np.full(hours, np.nan), window_variance(squared, hours)[:-1]] for hours in (24, 168, 720)]
    return squared, lagged, np.log(np.maximum(np.column_stack(lagged), VARIANCE_FLOOR))


def run_volatility(symbol, series, funding, start: str, protocol: Protocol, output: ResearchOutput) -> dict:
    perp = series["perp_hour"]
    time = perp.open_time_ms
    first = int(np.searchsorted(time, month_start(start)))
    market_specs = [("perp", perp)]
    if symbol == "BTCUSDT":
        market_specs.append(("spot", series["spot_hour"]))
    rate, age = funding.features(time)
    basis = closing_basis(perp, series["index_hour"])
    results = {}
    for name, prices in market_specs:
        squared, lagged, har = har_inputs(prices.close_price)
        extended = np.column_stack([har, rate, age, basis])
        results[name] = {}
        for days in protocol.volatility_days:
            hours = days * 24
            target = np.r_[window_variance(squared, hours), np.full(hours - 1, np.nan)]
            log_target = np.log(np.maximum(target, VARIANCE_FLOOR))
            daily = np.arange(first, len(time) - hours + 1, 24)
            # Forecast whenever the input is available. Score only matched outcomes.
            ordinary = daily[np.isfinite(har[daily]).all(axis=1)]
            augmented = daily[np.isfinite(extended[daily]).all(axis=1)]
            predictions = {}
            for model, features, decisions in (("har", har, ordinary), ("har_funding_basis", extended, augmented)):
                values = walk_forward_ridge(features, log_target, time + hours * HOUR_MS, time, decisions, protocol)
                predictions[model] = np.full(len(time), np.nan)
                predictions[model][decisions] = np.exp(np.clip(values, np.log(VARIANCE_FLOOR), 0))
            scored = augmented[np.isfinite(target[augmented])]
            actual = target[scored]
            forecasts = {"past_rv": lagged[protocol.volatility_days.index(days)][scored]} | {
                model: values[scored] for model, values in predictions.items()
            }
            base = Path(symbol) / "volatility" / name / f"{days}d"
            output.rows(base / "forecasts.csv.gz", {"decision_ms": time[scored], "actual_daily_variance": actual} | forecasts)
            losses = {model: _qlike(actual, prediction) for model, prediction in forecasts.items()}
            output.comparison(f"volatility_{name}", f"funding_basis_vs_har_{days}d", symbol,
                              time[scored] // DAY_MS, losses["har"] - losses["har_funding_basis"])
            results[name][f"{days}d"] = {
                "daily_forecasts": len(scored),
                "scheduled_days": len(daily),
                "scores": {
                    key: {"qlike": float(losses[key].mean()), "mae_daily_variance": float(np.abs(values - actual).mean())}
                    for key, values in forecasts.items()
                },
            }
            if name == "perp" and days == 1:
                results["sizing"] = _risk_sizing(symbol, series, funding, first, lagged[0], predictions, protocol, output)
    return results


def _risk_sizing(symbol, series, funding, first, past_rv, predictions, protocol, output) -> dict:
    perp = series["perp_hour"]
    schedule = perp.open_time_ms[first:]
    fixed_weight = protocol.risk_baseline_weight
    daily_target_vol = float(np.nanmedian(np.sqrt(past_rv[:first]))) * fixed_weight
    direction = np.sign(trailing_trend(perp.close_price)[first:-1])
    chosen = np.where(np.isfinite(predictions["har_funding_basis"]), predictions["har_funding_basis"], predictions["har"])
    daily = np.flatnonzero(np.isfinite(chosen))
    decisions = np.arange(first, len(perp.open_time_ms) - 1)
    asof = np.searchsorted(daily, decisions, side="right") - 1
    if np.any(asof < 0):
        raise ValueError("risk sizing needs an available variance forecast at the first decision")
    sizes = np.minimum(1, daily_target_vol / np.sqrt(chosen[daily[asof]]))
    weights = {"constant": direction * fixed_weight, "volatility_target": direction * sizes}
    result = {"target_daily_volatility": daily_target_vol, "simulation": {}}
    for scenario in SCENARIOS:
        result["simulation"][scenario.name] = {
            name: output.ledger(
                Path(symbol) / "volatility" / "sizing" / scenario.name / f"{name}.csv.gz",
                execute_perp(schedule, weight, perp, series["perp_minute"], funding, scenario),
                schedule, weight,
            ) for name, weight in weights.items()
        }
    return result
