"""Replay one isolated USDT position with mark-price and funding checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum

import numpy as np

from .margin_data import Settlement
from .research_data import MINUTE_MS

COLLATERAL = 1_000.0
FEE_BPS = 5.0
BRACKET_LIMIT = 25_000.0
LEVERAGES = (1, 2, 5, 10, 20)
RESERVES = (0.0, 250.0)
MAINTENANCE_RATES = (0.005, 0.01)


@dataclass(frozen=True)
class Mode:
    name: str
    trade_prices: bool = False
    closes_only: bool = False
    funding_first: bool = True
    pays_funding: bool = True


MODES = (
    Mode("mark_ohlc"),
    Mode("mark_ohlc_late_funding", funding_first=False),
    Mode("mark_close", closes_only=True),
    Mode("trade_ohlc", trade_prices=True),
    Mode("mark_ohlc_no_funding", pays_funding=False),
)


@dataclass(frozen=True)
class Position:
    direction: int
    leverage: int
    reserve: float
    rate: float
    entry: float

    @property
    def quantity(self) -> float:
        return self.direction * COLLATERAL * self.leverage / self.entry


def maintenance(notional: float | np.ndarray, rate: float) -> float | np.ndarray:
    # Continuous at the boundary: the second tier has twice the rate and
    # a maintenance deduction of BRACKET_LIMIT * rate.
    return rate * (notional + np.maximum(notional - BRACKET_LIMIT, 0))


def allocate_funding(free: float, isolated: float, payment: float) -> tuple[float, float]:
    updated = free + payment
    return max(updated, 0.0), isolated + min(updated, 0.0)


@dataclass(frozen=True)
class Breach:
    minute_ms: int
    exact_ms: int | None
    phase: str
    reference_price: float
    margin_buffer_usdt: float


@dataclass(frozen=True)
class FundingCash:
    time_ms: int
    mark: float
    rate: float
    paid_to_wallet_usdt: float
    free_usdt: float
    isolated_usdt: float


@dataclass(frozen=True)
class Replay:
    breach: Breach | None
    funding: list[FundingCash]
    final_isolated_usdt: float
    final_free_usdt: float
    min_margin_buffer_usdt: float
    entry_fee_usdt: float
    exit_fee_usdt: float | None
    price_pnl_usdt: float | None
    collateral_consumed_usdt: float
    pnl_usdt: float
    terminal_without_liquidation_usdt: float


def replay(
    entry_ms: int, mark: np.ndarray, trade: np.ndarray, settlements: list[Settlement], position: Position, mode: Mode,
) -> Replay:
    """The last supplied bar contributes only its open, the scheduled exit."""
    qty = position.quantity
    reference = trade if mode.trade_prices else mark
    adverse = 3 if mode.closes_only else (2 if qty > 0 else 1)
    exit_minute = len(reference) - 1
    exit_ms = entry_ms + exit_minute * MINUTE_MS
    applicable = [event for event in settlements if entry_ms < event.time_ms < exit_ms]
    free, isolated = position.reserve, COLLATERAL
    funding = []
    minimum = float("inf")

    def buffer(price):
        return isolated + qty * (price - position.entry) - maintenance(abs(qty) * price, position.rate)

    def observe(minute: int, price: float, phase: str, exact: int | None) -> Breach | None:
        nonlocal minimum
        value = float(buffer(price))
        minimum = min(minimum, value)
        if value <= 0:
            return Breach(entry_ms + minute * MINUTE_MS, exact, phase, float(price), value)
        return None

    def sweep(start: int, stop: int) -> Breach | None:
        nonlocal minimum
        if start >= stop:
            return None
        values = buffer(reference[start:stop, adverse])
        breached = np.flatnonzero(values <= 0)
        if not len(breached):
            minimum = min(minimum, float(values.min()))
            return None
        first = int(breached[0])
        if first:
            minimum = min(minimum, float(values[:first].min()))
        index = start + first
        stamp = entry_ms + index * MINUTE_MS
        if mode.closes_only:
            return observe(index, reference[index, 3], "minute close", stamp + MINUTE_MS - 1)
        return (observe(index, reference[index, 0], "minute open", stamp)
                or observe(index, reference[index, adverse], "intraminute extreme", None))

    breach = observe(0, reference[0, 0], "entry open", entry_ms)
    cursor = 0
    for event in applicable:
        if breach:
            break
        minute = (event.time_ms - entry_ms) // MINUTE_MS
        if minute < cursor:
            raise ValueError("multiple funding events in one minute")
        stamp = entry_ms + minute * MINUTE_MS
        breach = sweep(cursor, minute)
        if not breach and not mode.closes_only and event.time_ms > stamp:
            breach = observe(minute, reference[minute, 0], "minute open", stamp)
            if not breach and not mode.funding_first:
                breach = observe(minute, reference[minute, adverse], "extreme before funding (scenario)", None)
        if not breach:
            breach = observe(minute, event.mark, "funding mark before payment", event.time_ms)
        if breach:
            break
        payment = -qty * event.mark * event.rate if mode.pays_funding else 0.0
        free, isolated = allocate_funding(free, isolated, payment)
        funding.append(FundingCash(event.time_ms, event.mark, event.rate, payment, free, isolated))
        breach = observe(minute, event.mark, "funding mark after payment", event.time_ms)
        if not breach and not mode.closes_only and (mode.funding_first or event.time_ms == stamp):
            breach = observe(minute, reference[minute, adverse], "extreme after funding (scenario)", None)
        if not breach:
            breach = observe(minute, reference[minute, 3], "minute close", stamp + MINUTE_MS - 1)
        cursor = minute + 1
    if not breach:
        breach = (sweep(cursor, exit_minute)
                  or observe(exit_minute, reference[-1, 0], "scheduled exit reference", exit_ms))
    fee_rate = FEE_BPS / 10_000
    entry_cost = abs(qty) * position.entry * fee_rate
    terminal_fill = float(trade[-1, 0])
    exit_cost = abs(qty) * terminal_fill * fee_rate
    terminal_price = qty * (terminal_fill - position.entry)
    paid = fsum(event.paid_to_wallet_usdt for event in funding)
    terminal_funding = fsum(-qty * event.mark * event.rate for event in applicable) if mode.pays_funding else 0.0
    counterfactual = terminal_price + terminal_funding - entry_cost - exit_cost
    # No observable clearing price for the hypothetical position. The stress
    # scenario consumes all remaining posted collateral, preserving free cash.
    if breach:
        consumed = max(isolated, 0.0)
        return Replay(breach, funding, isolated, free, minimum, entry_cost, None, None,
                      consumed, paid - consumed - entry_cost, counterfactual)
    return Replay(None, funding, isolated, free, minimum, entry_cost, exit_cost, terminal_price,
                  0.0, terminal_price + paid - entry_cost - exit_cost, counterfactual)
