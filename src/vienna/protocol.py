"""Fixed first-pass research settings and causal walk-forward evaluation."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .forecast import ridge_predict
from .market import HOUR_MS

DAY_MS = 24 * HOUR_MS
WINDOWS = {
    "validation": ("2025-01", "2025-12"),
    "holdout": ("2026-01", "2026-11"),
}


@dataclass(frozen=True)
class Protocol:
    train_start: str = "2021-01"
    return_hours: tuple[int, ...] = (1, 4)
    volatility_days: tuple[int, ...] = (1, 7)
    lags: int = 48
    refit_hours: int = 168
    min_train_hours: int = 720
    ridge_alpha: float = 25.0
    trade_threshold_bps: float = 12.0
    risk_baseline_weight: float = 0.5
    carry_gross_weight: float = 0.98
    seed: int = 20261210
    bootstrap_draws: int = 2000
    bootstrap_days: tuple[int, ...] = (7, 14)


def walk_forward_ridge(
    features: np.ndarray,
    target: np.ndarray,
    label_end_ms: np.ndarray,
    time_ms: np.ndarray,
    decisions: np.ndarray,
    protocol: Protocol,
    *,
    embargo_ms: int = 0,
) -> np.ndarray:
    """Fit on outcomes fully observed by the start of each weekly test block."""
    valid_features = np.isfinite(features).all(axis=1)
    if len(decisions) == 0 or not valid_features[decisions].all():
        raise ValueError("evaluation requires complete past features at each decision")
    minutes = time_ms[decisions] - time_ms[decisions[0]]
    folds = minutes // (protocol.refit_hours * HOUR_MS)
    boundaries = np.r_[0, np.flatnonzero(np.diff(folds)) + 1, len(decisions)]
    result = np.empty(len(decisions))
    eligible = valid_features & np.isfinite(target)
    for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True):
        cutoff = time_ms[decisions[lo]] - embargo_ms
        stop = np.searchsorted(label_end_ms, cutoff, side="left")
        train = eligible[:stop]
        if train.sum() < protocol.min_train_hours:
            raise ValueError(f"weekly refit needs at least {protocol.min_train_hours} completed training rows")
        result[lo:hi] = ridge_predict(
            features[:stop][train], target[:stop][train], features[decisions[lo:hi]], protocol.ridge_alpha,
        )
    return result


def source_revision() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        if not (root / ".git").exists():
            return {"commit": None, "tracked_changes": None}
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        changes = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, text=True)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "tracked_changes": None}
    return {"commit": commit, "tracked_changes": bool(changes.strip())}
