"""Write audit artifacts and aggregate paired comparisons on shared UTC days."""

from __future__ import annotations

import csv
import gzip
from io import TextIOWrapper
from pathlib import Path

import numpy as np

from .ledger import Ledger
from .protocol import Protocol
from .research_stats import compare_days, daily_returns, holm, ledger_metrics


class ResearchOutput:
    def __init__(self, directory: Path, protocol: Protocol):
        self.directory = directory
        self.protocol = protocol
        self.comparisons: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    def rows(self, path: Path, columns: dict[str, np.ndarray]) -> None:
        destination = self.directory / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (destination.open("wb") as raw,
              gzip.GzipFile(fileobj=raw, filename="", mode="wb", compresslevel=3, mtime=0) as compressed,
              TextIOWrapper(compressed, encoding="utf-8", newline="") as stream):
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(zip(*columns.values(), strict=True))

    def ledger(self, path: Path, ledger: Ledger, decisions: np.ndarray, weights: np.ndarray) -> dict:
        if weights.ndim == 1:
            weights = weights[:, None]
        weights = np.vstack([weights, np.zeros(weights.shape[1])])
        columns = {"decision_ms": decisions, "fill_ms": ledger.time_ms, "equity": ledger.equity}
        for leg in range(ledger.price.shape[1]):
            columns |= {
                f"target_weight_{leg}": weights[:, leg],
                f"quantity_{leg}": ledger.quantity[:, leg],
                f"reference_price_{leg}": ledger.price[:, leg],
                f"traded_notional_{leg}": ledger.traded_notional[:, leg],
            }
            if ledger.deferred is not None:
                columns[f"fill_ms_{leg}"] = ledger.deferred.time_ms[:, leg]
                columns[f"fill_reference_{leg}"] = ledger.deferred.reference_price[:, leg]
        columns |= {name: getattr(ledger, name) for name in (
            "price_pnl", "funding_pnl", "commission", "spread", "slippage", "timing_cost",
        )}
        self.rows(path, columns)
        return ledger_metrics(ledger)

    def comparison(self, family: str, name: str, symbol: str, days: np.ndarray, change: np.ndarray) -> None:
        self.comparisons.setdefault((family, name), {})[symbol] = (days, change)

    def trade_comparison(self, family: str, name: str, symbol: str, candidate: Ledger, baseline: Ledger) -> None:
        days, a = daily_returns(candidate)
        other, b = daily_returns(baseline)
        if not np.array_equal(days, other):
            raise ValueError("comparison must use the same days for both implementations")
        self.comparison(family, name, symbol, days, a - b)

    def statistics(self) -> dict:
        families = {}
        for (family, name), members in self.comparisons.items():
            common = None
            for days, _ in members.values():
                common = days if common is None else np.intersect1d(common, days, assume_unique=True)
            assert common is not None
            aligned = np.column_stack([change[np.searchsorted(days, common)] for days, change in members.values()])
            families.setdefault(family, {})[name] = {
                "members": {symbol: compare_days(days, change, self.protocol) for symbol, (days, change) in members.items()},
                "pooled": compare_days(common, aligned, self.protocol),
            }
        primary = str(self.protocol.bootstrap_days[0])
        for tests in families.values():
            p_values = {
                name: test["pooled"]["bootstrap"][primary]["p_two_sided_centered"]
                for name, test in tests.items() if primary in test["pooled"]["bootstrap"]
            }
            for name, adjusted in holm(p_values).items():
                tests[name]["pooled"]["holm_p"] = adjusted
        return families
