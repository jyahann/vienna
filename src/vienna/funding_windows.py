"""Measure matched funding and non-funding windows without a trading model."""

from __future__ import annotations

import numpy as np

from .micro_data import Quotes, Trades
from .research_data import MINUTE_MS

WINDOW_MS = 15 * MINUTE_MS
CONTROL_OFFSET_MS = 120 * MINUTE_MS
DELAYS_SECONDS = (1, 10, 60)
FRESH_MS = 10_000
MIN_QUOTE_COVERAGE = 0.9


def trade_metrics(trades: Trades, anchor: int) -> dict:
    windows = {
        "pre": (anchor - WINDOW_MS, anchor),
        "post": (anchor, anchor + WINDOW_MS),
        "first_minute": (anchor, anchor + MINUTE_MS),
    }
    values = {}
    for name, (start, stop) in windows.items():
        lo, hi = np.searchsorted(trades.time_ms, [start, stop])
        notional = trades.notional[lo:hi]
        total = float(notional.sum())
        imbalance = float(notional @ trades.aggressor[lo:hi] / total) if total else None
        values |= {f"{name}_agg_trades": int(hi - lo), f"{name}_notional": total,
                   f"{name}_imbalance": imbalance, f"{name}_abs_imbalance": abs(imbalance) if imbalance is not None else None}
    marks = anchor + 1000 * np.array((0, *DELAYS_SECONDS))
    indices = np.searchsorted(trades.time_ms, marks, side="left")
    references = []
    for seconds, mark, index in zip((0, *DELAYS_SECONDS), marks, indices, strict=True):
        wait = int(trades.time_ms[index] - mark) if index < len(trades.time_ms) else None
        seen = wait is not None and wait <= FRESH_MS
        values[f"trade_wait_ms_{seconds}s"] = wait if seen else None
        references.append(float(trades.price[index]) if seen else None)
    for seconds, later in zip(DELAYS_SECONDS, references[1:], strict=True):
        first = references[0]
        move = (later / first - 1) * 10_000 if first is not None and later is not None else None
        values[f"trade_move_bps_{seconds}s"] = move
        values[f"trade_abs_move_bps_{seconds}s"] = abs(move) if move is not None else None
    return values


def quote_asof(quotes: Quotes, time_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_us = time_ms * 1000
    rows = np.searchsorted(quotes.arrival_us, time_us, side="right") - 1
    valid = rows >= 0
    valid[valid] = time_us[valid] - quotes.arrival_us[rows[valid]] <= FRESH_MS * 1000
    bid, ask, feed_delay = (np.full(len(time_ms), np.nan) for _ in range(3))
    bid[valid], ask[valid] = quotes.bid[rows[valid]], quotes.ask[rows[valid]]
    feed_delay[valid] = (quotes.arrival_us[rows[valid]] - quotes.exchange_us[rows[valid]]) / 1000
    return bid, ask, feed_delay


def quote_metrics(quotes: Quotes, anchor: int) -> dict:
    sample_ms = anchor + np.arange(-WINDOW_MS, WINDOW_MS, 1000)
    bid, ask, feed = quote_asof(quotes, sample_ms)
    spreads = (ask - bid) / ((bid + ask) / 2) * 10_000
    values = {}
    for name, side in (("pre", sample_ms < anchor), ("post", sample_ms >= anchor)):
        covered = side & np.isfinite(spreads)
        coverage = float(covered.sum() / side.sum())
        values[f"quote_{name}_coverage"] = coverage
        values[f"quote_{name}_spread_bps"] = float(spreads[covered].mean()) if coverage >= MIN_QUOTE_COVERAGE else None
        values[f"quote_{name}_median_capture_delay_ms"] = float(np.median(feed[covered])) if coverage >= MIN_QUOTE_COVERAGE else None
    bid, ask, _ = quote_asof(quotes, anchor + 1000 * np.array((0, *DELAYS_SECONDS)))
    mid = (bid + ask) / 2
    for index, seconds in enumerate(DELAYS_SECONDS, start=1):
        valid = np.isfinite(mid[0]) and np.isfinite(mid[index])
        values[f"quote_mid_abs_move_bps_{seconds}s"] = float(abs(mid[index] - mid[0]) / mid[0] * 10_000) if valid else None
        values[f"quote_buy_delay_bps_{seconds}s"] = float((ask[index] - ask[0]) / mid[0] * 10_000) if valid else None
        values[f"quote_sell_delay_bps_{seconds}s"] = float((bid[0] - bid[index]) / mid[0] * 10_000) if valid else None
    return values


def interest_metrics(snapshots: list[dict], anchor: int) -> dict:
    times = np.array([row["observation_ms"] for row in snapshots], dtype=np.int64)
    lo = int(np.searchsorted(times, anchor, side="left")) - 1
    hi = int(np.searchsorted(times, anchor, side="right"))
    before = snapshots[lo] if lo >= 0 and anchor - times[lo] <= 10 * MINUTE_MS else None
    after = snapshots[hi] if hi < len(times) and times[hi] - anchor <= 10 * MINUTE_MS else None
    change = (after["open_interest_quantity"] / before["open_interest_quantity"] - 1) * 100 if before and after else None
    return {
        "oi_before_ms": before["observation_ms"] if before else None,
        "oi_after_ms": after["observation_ms"] if after else None,
        "oi_change_pct": change,
    }


def paired_medians(pairs: list[tuple[dict, dict]]) -> dict:
    metrics = (
        "post_notional", "first_minute_notional", "post_abs_imbalance", "trade_wait_ms_0s",
        "trade_abs_move_bps_1s", "trade_abs_move_bps_10s", "trade_abs_move_bps_60s",
        "quote_pre_spread_bps", "quote_post_spread_bps", "quote_post_median_capture_delay_ms",
        "quote_mid_abs_move_bps_1s", "quote_mid_abs_move_bps_10s", "quote_mid_abs_move_bps_60s",
        "quote_buy_delay_bps_60s", "quote_sell_delay_bps_60s", "oi_change_pct",
    )
    result = {}
    for metric in metrics:
        matched = [(a[metric], b[metric]) for a, b in pairs if a.get(metric) is not None and b.get(metric) is not None]
        if matched:
            event, control = np.array(matched).T
            result[metric] = {"n": len(matched), "funding": float(np.median(event)), "control": float(np.median(control)),
                              "paired_delta": float(np.median(event - control))}
        else:
            result[metric] = {"n": 0, "funding": None, "control": None, "paired_delta": None}
    return result
