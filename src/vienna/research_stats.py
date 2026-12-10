"""Summarize execution and compare matched daily series with circular blocks."""

from __future__ import annotations

import numpy as np

from .execution import accounting
from .ledger import Ledger
from .protocol import DAY_MS, Protocol


def daily_returns(ledger: Ledger) -> tuple[np.ndarray, np.ndarray]:
    days = ledger.time_ms // DAY_MS
    last = np.r_[days[:-1] != days[1:], True]
    closes = ledger.equity[last]
    previous = np.r_[1.0, closes[:-1]]
    returns = np.divide(closes - previous, previous, out=np.zeros_like(closes), where=previous > 0)
    return days[last], returns


def ledger_metrics(ledger: Ledger) -> dict:
    _, daily = daily_returns(ledger)
    peaks = np.maximum.accumulate(np.r_[1.0, ledger.equity])[1:]
    tail_count = max(1, int(np.ceil(0.05 * len(daily))))
    return accounting(ledger) | {
        "sharpe_365": float(daily.mean() / daily.std(ddof=1) * np.sqrt(365)) if len(daily) > 1 and daily.std(ddof=1) > 0 else None,
        "drawdown": float(np.min(ledger.equity / peaks - 1)),
        "mean_worst_5pct_daily_return": float(np.sort(daily)[:tail_count].mean()),
        "exposure_fraction": float(np.average(
            np.any(ledger.quantity[:-1] != 0, axis=1), weights=np.diff(ledger.time_ms),
        )),
        "insolvent": bool(np.any(ledger.equity <= 0)),
    }


def compare_days(days: np.ndarray, improvement: np.ndarray, protocol: Protocol) -> dict:
    """Positive values favor the candidate. Columns share every bootstrap draw."""
    values = np.asarray(improvement, dtype=float)
    if values.ndim == 2:
        values = values.mean(axis=1)
    if not len(days) or len(days) != len(values) or not np.isfinite(values).all():
        raise ValueError("daily comparison requires a complete paired series")
    mean = float(values.mean())
    blocks = {}
    for length in protocol.bootstrap_days:
        if len(days) < 2 * length:
            continue
        rng = np.random.default_rng(protocol.seed)
        count = (len(days) + length - 1) // length
        starts = rng.integers(len(days), size=(protocol.bootstrap_draws, count))
        indices = (starts[:, :, None] + np.arange(length)) % len(days)
        sampled = values[indices.reshape(protocol.bootstrap_draws, -1)[:, :len(days)]].mean(axis=1)
        blocks[str(length)] = {
            "ci95": np.quantile(sampled, [0.025, 0.975]).tolist(),
            "p_two_sided_centered": float((1 + np.sum(np.abs(sampled - mean) >= abs(mean))) / (len(sampled) + 1)),
        }
    fold = (days - days[0]) // (protocol.refit_hours // 24)
    fold_means = [values[fold == index].mean() for index in np.unique(fold)]
    return {
        "paired_days": len(days),
        "mean_daily_advantage": mean,
        "positive_fold_fraction": float(np.mean(np.array(fold_means) > 0)),
        "bootstrap": blocks,
    }


def holm(p_values: dict[str, float]) -> dict[str, float]:
    adjusted = {}
    running_max = 0.0
    for i, (name, p_value) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running_max = max(running_max, min(1.0, (len(p_values) - i) * p_value))
        adjusted[name] = running_max
    return adjusted
