"""Compare taker execution with two queue scenarios for fixed-price maker orders."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import fsum

from .maker_data import LATENCY, MARKOUT, MAX_BOOK_AGE, WAIT, Book, Trade

MODES = ("immediate_taker", "trades_only", "displayed_depth_cap")
MAKER_FEE_BPS = 2.0
TAKER_FEE_BPS = 5.0
EPSILON = 1e-12


@dataclass(frozen=True)
class Fill:
    arrival: int
    exchange: int
    amount: float
    trade_id: int


def as_of(books: list[Book], stamps: list[int], clock: int) -> Book | None:
    idx = bisect_right(stamps, clock) - 1
    if idx < 0:
        return None
    book = books[idx]
    if (clock - book.arrival > MAX_BOOK_AGE or not 0 <= clock - book.exchange <= MAX_BOOK_AGE
            or not book.bids or not book.asks or book.bids[0][0] >= book.asks[0][0]):
        return None
    return book


def midpoint(book: Book) -> float:
    return (book.bids[0][0] + book.asks[0][0]) / 2


def sweep(book: Book | None, side: str, quantity: float) -> float | None:
    if quantity <= EPSILON:
        return 0.0
    if book is None:
        return None
    levels = book.asks if side == "buy" else book.bids
    notional = 0.0
    for price, available in levels:
        amount = min(quantity, available)
        notional += amount * price
        quantity -= amount
        if quantity <= EPSILON:
            return notional
    return None


def _visible_at(book: Book, side: str, price: float) -> float | None:
    if not book.bids or not book.asks or book.bids[0][0] >= book.asks[0][0]:
        return None
    levels = book.same_side(side)
    for level_price, size in levels:
        if price == level_price:
            return size
    deepest = levels[-1][0]
    inside = price >= deepest if side == "buy" else price <= deepest
    return 0.0 if inside else None


def passive_fills(
    books: list[Book], trades: list[Trade], side: str, limit: float, size: float, ahead: float,
    start: int, stop: int, *, use_depth: bool,
) -> list[Fill]:
    candidates = [trade for trade in trades if trade.side != side and trade.price == limit]
    events = candidates + books if use_depth else candidates
    events = sorted((event for event in events if start < event.exchange < stop and start < event.arrival < stop),
                    key=lambda event: (event.exchange, isinstance(event, Book), event.arrival))
    fills = []
    for event in events:
        if isinstance(event, Book):
            depth = _visible_at(event, side, limit)
            if depth is not None:
                ahead = min(ahead, depth)
            continue
        consumed = min(ahead, event.amount)
        ahead -= consumed
        fill = min(size, event.amount - consumed)
        if fill > EPSILON:
            fills.append(Fill(event.arrival, event.exchange, fill, event.identifier))
            size -= fill
            if size <= EPSILON:
                break
    return fills


def _cost(side: str, quantity: float, mid: float, maker: float, taker: float | None) -> dict:
    if taker is None:
        return {"price_cost_bps": None, "fee_cost_bps": None, "cost_bps": None}
    sign = 1 if side == "buy" else -1
    value = mid * quantity
    price = sign * (maker + taker - value) * 10_000 / value
    fee = (maker * MAKER_FEE_BPS + taker * TAKER_FEE_BPS) / value
    return {"price_cost_bps": price, "fee_cost_bps": fee, "cost_bps": price + fee}


def _markout(books: list[Book], stamps: list[int], fills: list[Fill], side: str, limit: float) -> tuple:
    observed = weighted = 0.0
    sign = 1 if side == "buy" else -1
    for fill in fills:
        future = as_of(books, stamps, fill.arrival + MARKOUT)
        if future is not None:
            observed += fill.amount
            weighted += fill.amount * sign * (midpoint(future) - limit) / limit * 10_000
    return observed, weighted / observed if observed > EPSILON else None


def replay(books: list[Book], trades: list[Trade], decision: int, side: str, quantity: float) -> tuple[list[dict], list[dict]]:
    stamps = [book.arrival for book in books]
    arrival = decision + LATENCY
    expiry = arrival + WAIT
    before = as_of(books, stamps, decision)
    activated = as_of(books, stamps, arrival)
    at_expiry = as_of(books, stamps, expiry)
    common = {"decision_us": decision, "arrival_us": arrival, "expiry_us": expiry, "side": side, "target_qty": quantity}
    if before is None or activated is None:
        return [common | {"mode": mode, "status": "missing decision or arrival book"} for mode in MODES], []
    limit = before.same_side(side)[0][0]
    arrival_price, ahead = activated.same_side(side)[0]
    mid = midpoint(activated)
    immediate = sweep(activated, side, quantity)
    common |= {"mid": mid, "limit": limit, "initial_ahead": ahead if arrival_price == limit else None}
    orders, audit = [], []
    for mode in MODES:
        fills = []
        if mode == "immediate_taker":
            fallback, status = immediate, "immediate"
        elif limit != arrival_price:
            fallback, status = immediate, "best price moved before arrival"
        else:
            fills = passive_fills(books, trades, side, limit, quantity, ahead, arrival, expiry,
                                  use_depth=mode == "displayed_depth_cap")
            remaining = max(0.0, quantity - fsum(fill.amount for fill in fills))
            fallback, status = sweep(at_expiry, side, remaining), "posted"
        maker_qty = fsum(fill.amount for fill in fills)
        maker_notional = maker_qty * limit
        marked, markout = _markout(books, stamps, fills, side, limit)
        orders.append(common | {"mode": mode, "status": status, "maker_qty": maker_qty,
                                "maker_notional": maker_notional, "taker_notional": fallback,
                                "markout_qty": marked, "markout_bps": markout}
                      | _cost(side, quantity, mid, maker_notional, fallback))
        audit.extend(common | {"mode": mode, "trade_id": fill.trade_id,
                               "fill_arrival_us": fill.arrival, "fill_exchange_us": fill.exchange,
                               "fill_qty": fill.amount} for fill in fills)
    return orders, audit
