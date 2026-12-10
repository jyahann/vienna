"""Forecast metrics and hourly linear-futures simulation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Simulation:
    positions: np.ndarray
    net_returns: np.ndarray
    equity: np.ndarray

    def summary(self) -> dict[str, float | int]:
        peaks = np.maximum.accumulate(np.r_[1.0, self.equity])[1:]
        active = self.positions != 0
        return {
            "net_return": float(self.equity[-1] - 1),
            "max_drawdown": float(np.min(self.equity / peaks - 1)),
            "traded_hours": int(active.sum()),
            "profitable_trade_fraction": (
                float(np.mean(self.net_returns[active] > 0)) if active.any() else 0.0
            ),
        }


def score(actual: np.ndarray, forecast: np.ndarray) -> dict[str, float | None]:
    error_bps = (actual - forecast) * 10_000
    active = forecast != 0
    return {
        "mae_bps": float(np.mean(np.abs(error_bps))),
        "rmse_bps": float(np.sqrt(np.mean(error_bps**2))),
        "direction_accuracy": (
            float(np.mean(np.sign(actual[active]) == np.sign(forecast[active])))
            if active.any() else None
        ),
    }


def cost_filtered_positions(forecast: np.ndarray, cost_bps: float) -> np.ndarray:
    cost = cost_bps / 10_000
    long_breakeven = 2 * cost / (1 - cost)
    short_breakeven = -2 * cost / (1 + cost)
    return np.select(
        [forecast > long_breakeven, forecast < short_breakeven], [1, -1]
    ).astype(np.int8)


def simulate(actual: np.ndarray, positions: np.ndarray, cost_bps: float) -> Simulation:
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 5000:
        raise ValueError("one-way cost must be finite and between 0 and 5,000 bps")
    # Costs apply to entry and exit notional, both measured against entry equity.
    cost = np.abs(positions) * cost_bps / 10_000 * (2 + actual)
    net = positions * actual - cost
    factors = 1 + net
    # A fully depleted account stays depleted for the rest of the simulation.
    equity = np.cumprod(np.maximum(factors, 0))
    return Simulation(positions, net, equity)
