"""Compare matched-quantity spot/perp carry on combined capital."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .execution import SCENARIOS, at_open
from .ledger import DeferredFills, simulate_ledger
from .research_data import MINUTE_MS, month_start

CARRY_EXIT_BASIS_SHOCK_BPS = 50


def carry_signals(schedule, funding):
    rate, _ = funding.features(schedule[:-1])
    if not np.isfinite(rate).all():
        raise ValueError("carry requires an observed settlement before each signal")
    return rate, {"positive_funding": rate > 0, "always_hedged": np.ones_like(rate), "flat": np.zeros_like(rate)}


def carry_executions(series, funding, schedule, rules, gross):
    """Run the common carry scenarios on a caller-supplied decision clock."""
    scenarios = [(scenario.name, scenario) for scenario in SCENARIOS] + [
        ("spot_leg_delay", SCENARIOS[1]), ("combined_stress", SCENARIOS[2]),
    ]
    for name, scenario in scenarios:
        delay = scenario.delay_minutes
        fill_time = schedule + delay * MINUTE_MS
        reference = np.column_stack([
            at_open(series["perp_minute" if delay else "perp_hour"], fill_time),
            at_open(series["spot_minute" if delay else "spot_hour"], fill_time),
        ])
        deferred = None
        simulation_funding = funding
        if name in {"spot_leg_delay", "combined_stress"}:
            spot_time = fill_time + MINUTE_MS
            late_quotes = np.column_stack([reference[:, 0], at_open(series["spot_minute"], spot_time)])
            if name == "combined_stress":
                late_quotes[-1, 0] *= 1 + CARRY_EXIT_BASIS_SHOCK_BPS / 10_000
                simulation_funding = replace(funding, rate=-np.abs(funding.rate))
            deferred = DeferredFills(np.column_stack([fill_time, spot_time]), late_quotes)

        # Weight each leg by its current price to target the same base quantity.
        # Gross exposure below 1× reserves capital for both fully backed legs.
        matched = gross * reference[:-1] / reference[:-1].sum(axis=1, keepdims=True) * [-1, 1]
        weights = {rule: matched * active[:, None] for rule, active in rules.items()}
        ledgers = {
            rule: simulate_ledger(
                fill_time, reference, weight, (scenario.perp_cost, scenario.spot_cost), simulation_funding,
                deferred=deferred,
            ) for rule, weight in weights.items()
        }
        yield name, weights, ledgers


def run_carry(symbol, series, funding, start, protocol, output) -> dict:
    perp = series["perp_hour"]
    first = int(np.searchsorted(perp.open_time_ms, month_start(start)))
    schedule = perp.open_time_ms[np.r_[np.arange(first, len(perp.open_time_ms) - 1, 24), len(perp.open_time_ms) - 1]]
    rate, rules = carry_signals(schedule, funding)
    output.rows(Path(symbol) / "carry" / "signals.csv.gz", {
        "decision_ms": schedule[:-1], "last_funding_rate": rate, "positive_funding": rules["positive_funding"],
    })
    results = {}
    for name, weights, ledgers in carry_executions(series, funding, schedule, rules, protocol.carry_gross_weight):
        results[name] = {
            rule: output.ledger(Path(symbol) / "carry" / name / f"{rule}.csv.gz", ledger, schedule, weights[rule])
            for rule, ledger in ledgers.items()
        }
        if name == "minute_delay":
            output.trade_comparison("carry", "positive_funding_vs_hedged", symbol, ledgers["positive_funding"], ledgers["always_hedged"])
    return results
