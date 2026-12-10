"""Simulate variation margin and individual fills on dated futures."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date
from math import floor

import numpy as np

from .dated_data import DatedMarket


@dataclass(frozen=True)
class DatedProtocol:
    initial_equity: float = 1_000_000.0
    gross_fraction: float = 0.5
    roll_buffer_days: int = 7
    trend_sessions: int = 63
    commission_per_side: float = 2.50
    execution_ticks: tuple[int, ...] = (1, 2)


@dataclass(frozen=True)
class DatedSignal:
    known_on: date
    execute_on: date
    near: str
    far: str
    trend_points: float
    curve_points: float


STRATEGIES = ("flat", "long_front", "trend", "curve_carry", "long_near_short_next")


def _pair(market: DatedMarket, known: date, execute: date, buffer: int) -> tuple[str, str]:
    candidates = [
        market.contracts[key] for key in market.settlement[known]
        if (market.contracts[key].expires - execute).days > buffer
    ]
    candidates.sort(key=lambda contract: contract.expires)
    if len(candidates) < 2:
        raise ValueError(f"{market.symbol}: fewer than two known expiries beyond the roll buffer on {execute}")
    return candidates[0].key, candidates[1].key


def signals(market: DatedMarket, start: date, end: date, protocol: DatedProtocol) -> list[DatedSignal]:
    days = market.sessions
    lo, hi = bisect_left(days, start), bisect_right(days, end)
    if lo <= protocol.trend_sessions or hi - lo < 2:
        raise ValueError(f"{market.symbol}: window needs earlier settlements and at least two execution dates")
    changes = []
    plans = []
    for index in range(lo - protocol.trend_sessions, hi):
        known, day = days[index - 1:index + 1]
        near, far = _pair(market, known, day, protocol.roll_buffer_days)
        if index >= lo:
            plans.append(DatedSignal(
                known, day, near, far, sum(changes[-protocol.trend_sessions:]),
                market.settlement[known][near] - market.settlement[known][far],
            ))
        # Update after forming this session's plan, on the same contract on
        # both dates. A roll never turns a gap between maturities into a move.
        if near not in market.settlement[day] or far not in market.settlement[day]:
            raise ValueError(f"{market.symbol}: missing planned settlement on {day} for {near} or {far}")
        changes.append(market.settlement[day][near] - market.settlement[known][near])
    return plans


def _target(market: DatedMarket, plan: DatedSignal, equity: float, strategy: str, gross: float) -> dict[str, int]:
    if strategy == "flat":
        return {}
    if strategy == "long_front":
        direction = 1
    elif strategy == "trend":
        direction = int(np.sign(plan.trend_points))
    elif strategy == "curve_carry":
        direction = int(np.sign(plan.curve_points))
    elif strategy == "long_near_short_next":
        direction = 1
    else:
        raise ValueError(f"unknown dated strategy: {strategy}")
    known = market.settlement[plan.known_on]
    buy_sell = strategy == "long_near_short_next"
    legs = (plan.near, plan.far) if buy_sell else (plan.near,)
    notional = market.multiplier * sum(max(abs(known[key]), market.sizing_floor_points) for key in legs)
    contracts = floor(equity * gross / notional) * direction
    if not contracts:
        return {}
    return {plan.near: contracts, plan.far: -contracts} if buy_sell else {plan.near: contracts}


def simulate_dated(
    market: DatedMarket, plans: list[DatedSignal], strategy: str, protocol: DatedProtocol, ticks: int,
) -> tuple[list[dict], list[dict]]:
    positions: dict[str, int] = {}
    cash = protocol.initial_equity
    ledger, fills = [], []
    for index, plan in enumerate(plans):
        marks = market.settlement[plan.execute_on]
        previous = market.settlement[plan.known_on]
        if any(key not in marks or key not in previous for key in positions):
            raise ValueError(f"{market.symbol}: held expiry lacks settlement on {plan.execute_on}")
        variation = market.multiplier * sum(qty * (marks[key] - previous[key]) for key, qty in positions.items())
        terminal = index == len(plans) - 1 or cash + variation <= 0
        target = {} if terminal else _target(market, plan, cash, strategy, protocol.gross_fraction)
        roll = bool(positions and target and positions.keys() != target.keys())
        total_contract_sides = 0
        for key in sorted(positions.keys() | target.keys()):
            change = target.get(key, 0) - positions.get(key, 0)
            if not change:
                continue
            if market.contracts[key].expires <= plan.execute_on:
                raise ValueError(f"{market.symbol}: cannot fill {key} at settlement on or after expiry")
            total_contract_sides += abs(change)
            fills.append({
                "known_on": plan.known_on, "trade_date": plan.execute_on, "contract": key,
                "quantity_change": change, "settlement_reference": marks[key],
                "commission": abs(change) * protocol.commission_per_side,
                "execution_cost": abs(change) * ticks * market.tick_points * market.multiplier,
                "reason": "terminal" if terminal else "roll" if roll else "rebalance",
            })
        commission = total_contract_sides * protocol.commission_per_side
        execution = total_contract_sides * ticks * market.tick_points * market.multiplier
        change = variation - commission - execution
        result = change / cash if cash > 0 else 0.0
        cash += change
        positions = target
        ledger.append({
            "known_on": plan.known_on, "trade_date": plan.execute_on,
            "near": plan.near, "far": plan.far, "positions": positions,
            "variation_margin": variation, "commission": commission, "execution_cost": execution,
            "trade_sides": total_contract_sides, "roll": roll, "return": result, "equity": cash,
        })
    return ledger, fills


def summarize_dated(ledger: list[dict], initial_equity: float) -> dict:
    equity = np.array([row["equity"] for row in ledger])
    returns = np.array([row["return"] for row in ledger])
    deviation = returns.std(ddof=1)
    peaks = np.maximum.accumulate(np.r_[initial_equity, equity])[1:]
    return {
        "net_return": float(equity[-1] / initial_equity - 1),
        "max_drawdown": float(np.min(equity / peaks - 1)),
        "sharpe_252": float(returns.mean() / deviation * np.sqrt(252)) if deviation > 0 else None,
        "variation_margin_usd": sum(row["variation_margin"] for row in ledger),
        "commission_usd": sum(row["commission"] for row in ledger),
        "execution_cost_usd": sum(row["execution_cost"] for row in ledger),
        "traded_contract_sides": sum(row["trade_sides"] for row in ledger),
        "roll_days": sum(row["roll"] for row in ledger),
        "exposed_sessions": sum(bool(row["positions"]) for row in ledger),
        "first_nonpositive_equity": next((row["trade_date"] for row in ledger if row["equity"] <= 0), None),
    }
