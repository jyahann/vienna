"""Mark linear positions and book executions and funding as cash flows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import HOUR_MS
from .research_data import Funding


@dataclass(frozen=True)
class ExecutionCost:
    commission_bps: float
    half_spread_bps: float = 0.0
    slippage_bps: float = 0.0


@dataclass(frozen=True)
class DeferredFills:
    time_ms: np.ndarray
    reference_price: np.ndarray


@dataclass(frozen=True)
class Ledger:
    time_ms: np.ndarray
    price: np.ndarray
    quantity: np.ndarray
    traded_notional: np.ndarray
    price_pnl: np.ndarray
    funding_pnl: np.ndarray
    commission: np.ndarray
    spread: np.ndarray
    slippage: np.ndarray
    timing_cost: np.ndarray
    equity: np.ndarray
    deferred: DeferredFills | None


def simulate_ledger(
    time_ms: np.ndarray,
    prices: np.ndarray,
    target_weights: np.ndarray,
    costs: tuple[ExecutionCost, ...],
    funding: Funding | None = None,
    *,
    deferred: DeferredFills | None = None,
) -> Ledger:
    """Use signed fractions of equity at each decision and close at the final price.

    Prices and weights are time by leg, with funding on the first leg. A funding
    event at a fill time uses the position held immediately before the fill.
    """
    prices = np.asarray(prices, dtype=float)
    target_weights = np.asarray(target_weights, dtype=float)
    time_ms = np.asarray(time_ms)
    if prices.ndim != 2 or len(prices) < 2 or len(time_ms) != len(prices):
        raise ValueError("provide at least two dated prices for each leg")
    if target_weights.shape != prices[:-1].shape or len(costs) != prices.shape[1]:
        raise ValueError("provide a cost per leg and weights for every price before the terminal fill")
    if not (np.all(np.diff(time_ms) > 0) and np.all(np.isfinite(prices) & (prices > 0))):
        raise ValueError("prices must be finite and positive with increasing fill times")
    if deferred is not None:
        if (deferred.time_ms.shape != prices.shape or deferred.reference_price.shape != prices.shape
                or np.any(deferred.time_ms < time_ms[:, None])
                or np.any(deferred.time_ms[:-1] >= time_ms[1:, None])
                or not np.all(np.isfinite(deferred.reference_price) & (deferred.reference_price > 0))
                or (funding is not None and not np.array_equal(deferred.time_ms[:, 0], time_ms))):
            raise ValueError("deferred fills must complete before the next decision, with funding on the immediate leg")
    if not np.isfinite(target_weights).all() or np.any(np.abs(target_weights).sum(axis=1) > 1 + 1e-12):
        raise ValueError("gross target weight must be at most 1× equity")
    fee, half_spread, slippage_rate = (
        np.array([getattr(cost, name) for cost in costs]) / 10_000
        for name in ("commission_bps", "half_spread_bps", "slippage_bps")
    )
    if not all(np.all(np.isfinite(x) & (x >= 0)) for x in (fee, half_spread, slippage_rate)):
        raise ValueError("execution costs must be finite and nonnegative")
    adverse_fill = half_spread + slippage_rate
    if np.any(fee + adverse_fill >= 0.1):
        raise ValueError("execution cost per leg must be below 1,000 bps")

    funding_unit = np.zeros(len(time_ms))
    if funding is not None:
        in_window = (funding.time_ms > time_ms[0]) & (funding.time_ms <= time_ms[-1])
        stale = funding.proxy_age_ms is not None and np.any(
            in_window & ~funding.mark_observed & (funding.proxy_age_ms >= HOUR_MS),
        )
        if stale or not np.isfinite(funding.mark[in_window]).all():
            raise ValueError("settlement mark missing or more than an hour old during simulation")
        settled = np.searchsorted(funding.time_ms[in_window], time_ms, side="right")
        cumulative = np.r_[0.0, np.cumsum(funding.mark[in_window] * funding.rate[in_window])]
        funding_unit[1:] = np.diff(cumulative[settled])

    weights = np.vstack([target_weights, np.zeros(prices.shape[1])])
    quantity = np.zeros_like(prices)
    turnover = np.zeros_like(prices)
    price_pnl = np.zeros(len(prices))
    funding_pnl = np.zeros(len(prices))
    commission = np.zeros(len(prices))
    spread = np.zeros(len(prices))
    slippage = np.zeros(len(prices))
    timing = np.zeros(len(prices))
    equity = np.zeros(len(prices))
    held = np.zeros(prices.shape[1])
    cash = 1.0
    previous_price = prices[0]
    for i, (price, weight) in enumerate(zip(prices, weights, strict=True)):
        price_pnl[i] = held @ (price - previous_price)
        funding_pnl[i] = -held[0] * funding_unit[i]
        cash_before_fill = cash + price_pnl[i] + funding_pnl[i]

        # Solve for size against post-cost equity. The cost rate bounds the
        # contraction, so the fixed point converges even for a full reversal.
        cash = cash_before_fill
        while True:
            desired = weight * (max(cash, 0.0) / price)
            trade = desired - held
            reference_notional = abs(trade) * price
            fill_notional = reference_notional * (1 + np.sign(trade) * adverse_fill)
            commission[i] = fill_notional @ fee
            spread[i] = reference_notional @ half_spread
            slippage[i] = reference_notional @ slippage_rate
            after_cost = cash_before_fill - commission[i] - spread[i] - slippage[i]
            if abs(after_cost - cash) <= 1e-12 * max(1, abs(cash_before_fill)):
                break
            cash = after_cost

        held = desired
        cash = after_cost
        if deferred is not None:
            # Quantity is fixed using the contemporaneous reference and the
            # assumed costs. Only cash flows depend on the later actual fill.
            actual_price = deferred.reference_price[i]
            timing[i] = trade @ (actual_price - price)
            reference_notional = abs(trade) * actual_price
            fill_notional = reference_notional * (1 + np.sign(trade) * adverse_fill)
            commission[i] = fill_notional @ fee
            spread[i] = reference_notional @ half_spread
            slippage[i] = reference_notional @ slippage_rate
            cash = cash_before_fill - commission[i] - spread[i] - slippage[i] - timing[i]
        quantity[i] = held
        turnover[i] = fill_notional
        equity[i] = cash
        previous_price = price

    return Ledger(time_ms, prices, quantity, turnover, price_pnl, funding_pnl, commission, spread, slippage, timing, equity, deferred)
