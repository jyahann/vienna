"""Run the frozen HAR and carry comparisons on their registered clocks."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .carry_experiment import CARRY_EXIT_BASIS_SHOCK_BPS, carry_executions, carry_signals
from .execution import SCENARIOS
from .ledger import Ledger
from .market import HOUR_MS, Candles
from .micro_data import utc_day_start
from .prospective_protocol import ALPHA, CARRY_SCENARIO, CARRY_TEST, HAR_TEST, HISTORY_END, HISTORY_SHA256
from .prospective_protocol import MIN_POSITIVE_WEEK_FRACTION, PRIMARY, PROTOCOL, REGISTERED_ON, SYMBOLS, Window, pinned_history
from .protocol import DAY_MS, source_revision, walk_forward_ridge
from .research_data import MINUTE_MS, Funding, load_funding, load_series
from .research_output import ResearchOutput
from .volatility_experiment import VARIANCE_FLOOR, _qlike, har_inputs, window_variance


def _perp_history(symbol: str, end: str, cache: Path, hashes: dict[str, str]) -> Candles:
    known = load_series(symbol, "perp_hour", PROTOCOL.train_start, HISTORY_END, cache, hashes)
    if end == HISTORY_END:
        return known
    rolling = load_series(symbol, "perp_hour", "2026-12", end, cache)
    return Candles(
        np.concatenate((known.open_time_ms, rolling.open_time_ms)),
        np.concatenate((known.open_price, rolling.open_price)),
        np.concatenate((known.close_price, rolling.close_price)),
        known.archives + rolling.archives,
    )


def _require_funding(funding: Funding, start: int, stop: int, symbol: str) -> None:
    stamps = funding.time_ms
    left = int(np.searchsorted(stamps, start, side="left")) - 1
    right = int(np.searchsorted(stamps, stop, side="right"))
    # The clock also needs the last realized rate before the opening decision.
    if left < 0 or right <= left + 1:
        raise ValueError(f"{symbol}: missing opening or evaluation funding events")
    intervals = funding.interval_hours[left:right]
    steps = np.maximum(intervals[:-1], intervals[1:]) * HOUR_MS + MINUTE_MS
    if np.any(np.diff(stamps[left:right]) > steps) or stop - stamps[right - 1] > intervals[-1] * HOUR_MS + MINUTE_MS:
        raise ValueError(f"{symbol}: a settled funding interval is missing in the evaluation window")
    if not np.all(funding.mark_observed[left + 1:right]):
        raise ValueError(f"{symbol}: a settlement mark in the evaluation window is unavailable")


def _har(symbol: str, perp: Candles, first: int, stop: int, output: ResearchOutput) -> dict:
    time = perp.open_time_ms
    squared, lagged, features = har_inputs(perp.close_price)
    forecasts = {}
    for days, past in zip(PROTOCOL.volatility_days, lagged[:2], strict=True):
        hours = days * 24
        stamps = np.arange(first, stop - hours * HOUR_MS + DAY_MS, DAY_MS)
        rows = np.searchsorted(time, stamps)
        valid_clock = np.array_equal(time[rows], stamps)
        target = np.r_[window_variance(squared, hours), np.full(hours - 1, np.nan)]
        if not valid_clock or not np.isfinite(features[rows]).all() or not np.isfinite(target[rows]).all():
            raise ValueError(f"{symbol}: incomplete decisions or realized targets for the registered {days}-day forecast")
        prediction = walk_forward_ridge(features, np.log(np.maximum(target, VARIANCE_FLOOR)),
                                        time + hours * HOUR_MS, time, rows, PROTOCOL)
        har = np.exp(np.clip(prediction, np.log(VARIANCE_FLOOR), 0))
        persistence, observed = past[rows], target[rows]
        loss_har, loss_past = _qlike(observed, har), _qlike(observed, persistence)
        output.rows(Path(symbol) / f"har-{days}d.csv.gz", {
            "decision_ms": stamps, "target_end_ms": stamps + hours * HOUR_MS, "realized_daily_variance": observed,
            "har": har, "past_rv": persistence, "har_qlike": loss_har, "past_rv_qlike": loss_past,
        })
        family, test = (PRIMARY, HAR_TEST) if days == 1 else ("secondary", f"har_vs_past_rv_{days}d")
        output.comparison(family, test, symbol, stamps // DAY_MS, loss_past - loss_har)
        forecasts[f"{days}d"] = {"observations": len(rows), "har_qlike": float(loss_har.mean()),
                                 "past_rv_qlike": float(loss_past.mean())}
    return forecasts


def interval_returns(ledger: Ledger) -> np.ndarray:
    """Assign each execution interval to its signal day, including the first entry fee."""
    previous = np.r_[1.0, ledger.equity[1:-1]]
    return np.divide(ledger.equity[1:] - previous, previous, out=np.zeros_like(previous), where=previous > 0)


def _carry(symbol: str, series: dict, funding: Funding, first: int, stop: int, output: ResearchOutput) -> dict:
    schedule = np.r_[np.arange(first, stop, DAY_MS), stop - HOUR_MS]
    rates, rules = carry_signals(schedule, funding)
    output.rows(Path(symbol) / "carry" / "signals.csv.gz", {
        "decision_ms": schedule[:-1], "last_realized_funding_rate": rates, "positive_funding": rules["positive_funding"],
    })
    results = {}
    for name, weights, ledgers in carry_executions(series, funding, schedule, rules, PROTOCOL.carry_gross_weight):
        intervals = {rule: interval_returns(ledger) for rule, ledger in ledgers.items()}
        path = Path(symbol) / "carry" / name
        output.rows(path / "interval-returns.csv.gz", {"decision_ms": schedule[:-1]} | intervals)
        results[name] = {rule: output.ledger(path / f"{rule}.csv.gz", ledger, schedule, weights[rule])
                         for rule, ledger in ledgers.items()}
        if name == CARRY_SCENARIO:
            diff = intervals["positive_funding"] - intervals["always_hedged"]
            output.comparison(PRIMARY, CARRY_TEST, symbol, schedule[:-1] // DAY_MS, diff)
    return results


def _decision(pooled: dict, expected: int, net: float | None = None) -> dict:
    primary = pooled["bootstrap"].get(str(PROTOCOL.bootstrap_days[0]))
    if pooled["paired_days"] != expected or not primary or "holm_p" not in pooled:
        return {"status": "inconclusive_incomplete_pairs"}
    criteria = {"positive_ci_lower_bound": primary["ci95"][0] > 0, "holm_p_below_alpha": pooled["holm_p"] < ALPHA,
                "positive_in_majority_of_blocks": pooled["positive_fold_fraction"] > MIN_POSITIVE_WEEK_FRACTION}
    if net is not None:
        criteria["positive_pooled_net_return"] = net > 0
    return {"status": "passed" if all(criteria.values()) else "did_not_pass", "criteria": criteria}


def evaluate(window: Window, cache: Path, directory: Path, *, rehearsal: bool) -> dict:
    output = ResearchOutput(directory, PROTOCOL)
    start = utc_day_start(window.start.isoformat())
    stop = utc_day_start(window.stop.isoformat())
    archive_hashes = pinned_history()
    symbols = {}
    for symbol in SYMBOLS:
        perp = _perp_history(symbol, window.last_month, cache, archive_hashes)
        contracts = {"perp_hour": perp, "spot_hour": load_series(symbol, "spot_hour", window.first_month, window.last_month, cache)}
        for series, offsets in (("perp_minute", (1,)), ("spot_minute", (1, 2))):
            contracts[series] = load_series(symbol, series, window.first_month, window.last_month, cache, minute_offsets=offsets)
        mark = load_series(symbol, "mark_hour", window.funding_warmup_month, window.last_month, cache)
        contracts["mark_hour"] = mark
        funding = load_funding(symbol, window.funding_warmup_month, window.last_month, cache, mark)
        _require_funding(funding, start, stop - HOUR_MS + MINUTE_MS, symbol)
        symbols[symbol] = {
            "har": _har(symbol, perp, start, stop, output), "carry": _carry(symbol, contracts, funding, start, stop, output),
            "archives": {kind: [asdict(item) for item in data.archives] for kind, data in contracts.items()},
            "funding": funding.coverage(), "funding_archives": [asdict(item) for item in funding.archives],
            "funding_api_snapshot": asdict(funding.api_snapshot),
        }
        print(f"Scored {symbol}", flush=True)
    comparisons = output.statistics()
    net = fmean(asset["carry"][CARRY_SCENARIO]["positive_funding"]["net_return"] for asset in symbols.values())
    decisions = None if rehearsal else {
        HAR_TEST: _decision(comparisons[PRIMARY][HAR_TEST]["pooled"], window.days),
        CARRY_TEST: _decision(comparisons[PRIMARY][CARRY_TEST]["pooled"], window.days, net),
    }
    return {
        "phase": "historical_rehearsal" if rehearsal else "preregistered_prospective",
        "registration_utc": REGISTERED_ON.isoformat(), "source": source_revision(),
        "start_utc_inclusive": window.start.isoformat(), "stop_utc_exclusive": window.stop.isoformat(),
        "scheduled_days": window.days, "pinned_history_sha256": HISTORY_SHA256,
        "protocol": asdict(PROTOCOL), "scenarios": [asdict(scenario) for scenario in SCENARIOS],
        "carry_terminal_spread_shock_bps": CARRY_EXIT_BASIS_SHOCK_BPS,
        "primary_carry_net_return_equal_initial_capital": net, "symbols": symbols, "comparisons": comparisons,
        "preregistered_decisions": decisions,
    }
