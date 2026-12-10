"""Walk-forward ridge forecasts adapted from Time_Series under the MIT license."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class Forecasts:
    ridge: np.ndarray
    persistence: np.ndarray
    zero: np.ndarray
    refits: int


def walk_forward(
    returns: np.ndarray, *, lags: int, initial_hours: int, refit_hours: int, alpha: float
) -> Forecasts:
    """Refit on completed candles and forecast one candle at a time."""
    if not 1 <= lags < initial_hours < len(returns):
        raise ValueError("require 1 <= lags < initial training hours < candle count")
    if refit_hours < 1 or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("refit hours and finite ridge alpha must be positive")

    # The feature row for hour t ends with the completed return at t-1.
    lagged = sliding_window_view(returns, lags + 1)
    features = lagged[:, :-1]
    labels = lagged[:, -1]
    first_test = initial_hours - lags
    ridge = np.empty(len(labels) - first_test)
    refits = 0

    for origin in range(first_test, len(labels), refit_hours):
        stop = min(origin + refit_hours, len(labels))
        train = features[:origin]
        center = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale == 0] = 1
        train = (train - center) / scale
        target = labels[:origin]
        intercept = target.mean()
        penalty = alpha * np.eye(lags)
        weights = np.linalg.solve(train.T @ train + penalty, train.T @ (target - intercept))
        ridge[origin - first_test : stop - first_test] = (
            (features[origin:stop] - center) / scale @ weights + intercept
        )
        refits += 1

    return Forecasts(
        ridge=ridge,
        persistence=features[first_test:, -1].copy(),
        zero=np.zeros_like(ridge),
        refits=refits,
    )
