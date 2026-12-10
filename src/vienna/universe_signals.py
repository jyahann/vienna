"""Select contracts using only observations and notices known at decision time."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import log
from statistics import median

from .market import HOUR_MS
from .protocol import DAY_MS
from .universe_data import Notice, epoch, in_pilot


@dataclass(frozen=True)
class CrossSectionProtocol:
    first_entry: int = epoch("2026-07-06")
    last_exit: int = epoch("2026-11-30")
    decision_lead_days: int = 1
    holding_days: int = 7
    liquidity_days: int = 21
    liquidity_minimum_usdt: float = 5_000_000
    max_members: int = 20
    minimum_members: int = 10
    score_days: int = 3
    momentum_days: int = 14
    costs_bps: tuple[int, ...] = (6, 12)


@dataclass(frozen=True)
class Observations:
    trade: dict[int, list]
    index: dict[int, list]
    funding: list[list]


def utc(stamp: int) -> str:
    return datetime.fromtimestamp(stamp / 1000, timezone.utc).isoformat()


def history(panel: dict, symbol: str) -> Observations:
    record = panel["data"][symbol]
    return Observations({row[0]: row for row in record["trade"]}, {row[0]: row for row in record["index"]}, record["funding"])


def blocked(notice: Notice | None, known_by: int, entry: int, exit_at: int) -> bool:
    return bool(notice and notice.known_ms <= known_by and (notice.reduce_only_ms <= entry or notice.settlement_ms <= exit_at))


def candidate(
    series: Observations, notice: Notice | None, decision: int, entry: int, exit_at: int, protocol: CrossSectionProtocol,
) -> tuple[dict[str, float] | None, str]:
    if blocked(notice, decision, entry, exit_at):
        return None, "known delisting"
    trail = list(range(decision - protocol.liquidity_days * DAY_MS, decision, DAY_MS))
    trade = [series.trade.get(day) for day in trail]
    if any(not bar or not bar[4] or bar[3] <= 0 for bar in trade):
        return None, "incomplete trailing trade history"
    liquidity = median(bar[3] for bar in trade)
    if liquidity < protocol.liquidity_minimum_usdt:
        return None, "below trailing liquidity minimum"
    index = [series.index.get(day) for day in trail[-protocol.score_days:]]
    if any(not bar or not bar[4] for bar in index):
        return None, "incomplete trailing index history"
    start = decision - protocol.score_days * DAY_MS
    funding = [row for row in series.funding if start <= row[0] < decision]
    if (len(funding) < protocol.score_days or funding[0][0] - start > 12 * HOUR_MS
            or decision - funding[-1][0] > 12 * HOUR_MS):
        return None, "incomplete trailing funding history"
    basis = sum(log(a[2] / b[2]) for a, b in zip(trade[-protocol.score_days:], index, strict=True)) / protocol.score_days
    return {
        "liquidity_usdt": float(liquidity),
        "basis": basis,
        "funding_daily": sum(row[2] for row in funding) / protocol.score_days,
        "momentum": log(trade[-1][2] / trade[-1 - protocol.momentum_days][2]),
    }, "eligible"


def _ranks(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values, key=values.get)
    ranks = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and values[ordered[j]] == values[ordered[i]]:
            j += 1
        for symbol in ordered[i:j]:
            ranks[symbol] = (i + j - 1) / 2 / max(1, len(ordered) - 1)
        i = j
    return ranks


def weights_for(members: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    if not members:
        return {}
    basis = {symbol: -features["basis"] for symbol, features in members.items()}
    funding = {symbol: -features["funding_daily"] for symbol, features in members.items()}
    momentum = {symbol: features["momentum"] for symbol, features in members.items()}
    basis_rank, funding_rank = _ranks(basis), _ranks(funding)
    combined = {symbol: (basis_rank[symbol] + funding_rank[symbol]) / 2 for symbol in members}
    weight_sets = {}
    count = max(1, len(members) // 5)
    leg_weight = 0.5 / count
    for name, score in (("momentum", momentum), ("low_basis", basis), ("low_funding", funding), ("combined", combined)):
        ordered = sorted(score, key=lambda symbol: (score[symbol], symbol))
        if score[ordered[-1]] == score[ordered[0]]:
            weight_sets[name] = {}
            continue
        weight_sets[name] = {symbol: -leg_weight for symbol in ordered[:count]} | {symbol: leg_weight for symbol in ordered[-count:]}
    return weight_sets


def snapshots(panel: dict, protocol: CrossSectionProtocol):
    notices = {row["symbol"]: Notice(**row) for row in panel["notices"]}
    market = {symbol: history(panel, symbol) for symbol in panel["data"]}
    holding_ms = protocol.holding_days * DAY_MS
    for entry in range(protocol.first_entry, protocol.last_exit, holding_ms):
        exit_at = entry + holding_ms
        if exit_at > protocol.last_exit:
            break
        decision = entry - protocol.decision_lead_days * DAY_MS
        eligible, audit = {}, []
        for symbol, series in market.items():
            features, reason = candidate(series, notices.get(symbol), decision, entry, exit_at, protocol)
            if features is not None and in_pilot(symbol):
                eligible[symbol] = features
            audit.append({"symbol": symbol, "in_pilot": in_pilot(symbol), "status": reason} | (features or {}))
        ranked = sorted(eligible, key=lambda symbol: (-eligible[symbol]["liquidity_usdt"], symbol))[:protocol.max_members]
        members = {symbol: eligible[symbol] for symbol in ranked}
        yield decision, entry, exit_at, members, audit
