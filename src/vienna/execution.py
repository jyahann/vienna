"""Compare fills on the same signal clock under explicit cost assumptions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ledger import ExecutionCost, Ledger, simulate_ledger
from .market import Candles
from .research_data import MINUTE_MS, Funding


@dataclass(frozen=True)
class Scenario:
    name: str
    delay_minutes: int
    perp_cost: ExecutionCost
    spot_cost: ExecutionCost


# Scenario inputs in basis points. Spread and slippage are assumptions until
# calibrated against historical quotes, and fees are not account-specific.
BASE_PERP = ExecutionCost(4, 1, 1)
BASE_SPOT = ExecutionCost(10, 1, 1)
SCENARIOS = (
    Scenario("boundary", 0, BASE_PERP, BASE_SPOT),
    Scenario("minute_delay", 1, BASE_PERP, BASE_SPOT),
    Scenario("minute_stress", 1, ExecutionCost(4, 2, 2), ExecutionCost(10, 2, 2)),
)


def at_open(candles: Candles, time_ms: np.ndarray) -> np.ndarray:
    rows = np.searchsorted(candles.open_time_ms, time_ms)
    if np.any(rows >= len(candles.open_time_ms)) or not np.array_equal(candles.open_time_ms[rows], time_ms):
        raise ValueError("missing reference price at a scheduled execution time")
    return candles.open_price[rows]


def execute_perp(
    decisions: np.ndarray,
    weights: np.ndarray,
    hourly: Candles,
    minute: Candles,
    funding: Funding,
    scenario: Scenario,
) -> Ledger:
    fill_times = decisions + scenario.delay_minutes * MINUTE_MS
    prices = at_open(minute if scenario.delay_minutes else hourly, fill_times)
    return simulate_ledger(fill_times, prices[:, None], weights[:, None], (scenario.perp_cost,), funding)


def accounting(ledger: Ledger) -> dict[str, float | None]:
    price_pnl = float(ledger.price_pnl.sum())
    funding_pnl = float(ledger.funding_pnl.sum())
    volume = float(ledger.traded_notional.sum())
    return {
        "price_pnl": price_pnl,
        "funding_pnl": funding_pnl,
        "commission": float(ledger.commission.sum()),
        "spread": float(ledger.spread.sum()),
        "slippage": float(ledger.slippage.sum()),
        "timing_cost": float(ledger.timing_cost.sum()),
        "traded_notional_per_initial_equity": volume,
        "net_return": float(ledger.equity[-1] - 1),
        "break_even_total_cost_bps_on_realized_volume": (price_pnl + funding_pnl) / volume * 10_000 if volume else None,
    }
