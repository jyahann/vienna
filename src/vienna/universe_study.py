"""Run the historical-universe pilot and write weekly execution and coverage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, replace
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import BadZipFile

import numpy as np

from .protocol import DAY_MS, Protocol, source_revision
from .research_output import ResearchOutput
from .universe_data import Notice, build_panel, epoch
from .universe_execution import PaymentMarks, components, price_leg
from .universe_signals import CrossSectionProtocol, history, snapshots, utc, weights_for


def _csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def _notice_audit(panel: dict) -> list[dict]:
    rows = []
    for saved in panel["notices"]:
        notice = Notice(**saved)
        contract = history(panel, notice.symbol)
        before = [bar for bar in contract.trade.values() if bar[0] < notice.settlement_ms and bar[3] > 0]
        rows.append(saved | {
            "audit_only": notice.symbol in panel["audit_only_symbols"],
            "last_positive_volume_bar_open_before_settlement": utc(max(row[0] for row in before)) if before else None,
            "daily_rows_after_settlement": sum(row[0] >= notice.settlement_ms for row in contract.trade.values()),
            "funding_rows_after_settlement": sum(row[0] >= notice.settlement_ms for row in contract.funding),
        })
    return rows


def _summary(weeks: list[dict]) -> dict:
    priced = [week for week in weeks if week["net_return"] is not None]
    complete = len(weeks) == len(priced)
    equity = 1.0
    peak = equity
    drawdown = 0.0
    for row in priced:
        if equity > 0:
            equity *= 1 + row["net_return"]
        peak = max(peak, equity)
        drawdown = min(drawdown, equity / peak - 1)
    returns = np.array([week["net_return"] for week in priced])
    deviation = returns.std(ddof=1) if len(returns) > 1 else 0.0
    return {
        "planned_weeks": len(weeks), "priced_weeks": len(priced),
        "unpriced_weeks": [row["entry_utc"] for row in weeks if row["net_return"] is None],
        "net_return": equity - 1 if complete else None,
        "max_drawdown_weekly": drawdown if complete else None,
        "sharpe_52": float(np.mean(returns) / deviation * np.sqrt(52)) if complete and deviation > 0 else None,
        "total_entry_exit_notional_per_weekly_equity": sum(row["turnover"] for row in priced),
        "cancelled_legs": sum(row["cancelled_legs"] for row in weeks),
        "early_close_legs": sum(row["early_close_legs"] for row in weeks),
    }


def _attribution(weeks: list[dict], contributions: dict) -> list[dict]:
    portfolios = defaultdict(dict)
    for week in weeks:
        portfolios[week["strategy"], week["cost_bps"]][week["entry_utc"]] = week["net_return"]
    rows = []
    for (strategy, bps, symbol), legs in sorted(contributions.items()):
        portfolio = portfolios[strategy, bps]
        priced = [value for value in legs.values() if value is not None]
        equity = None
        if all(value is not None for value in portfolio.values()):
            equity = 1.0
            for date, total in portfolio.items():
                equity *= 1 + total - legs.get(date, 0.0)
                if equity <= 0:
                    break
        rows.append({
            "strategy": strategy, "cost_bps": bps, "symbol": symbol,
            "target_legs": len(legs), "priced_legs": len(priced),
            "sum_of_weekly_net_contributions": fsum(priced) if len(priced) == len(legs) else None,
            "compounded_portfolio_return_excluding_contribution": equity - 1 if equity is not None else None,
        })
    return rows


def run_study(panel_path: Path, cache: Path, output: Path) -> None:
    content = panel_path.read_bytes()
    panel = json.loads(content)
    protocol = CrossSectionProtocol()
    stats = replace(Protocol(), bootstrap_days=(2, 4), refit_hours=28 * 24)
    statistics = ResearchOutput(output, stats)
    marks = PaymentMarks(cache, protocol.first_entry - DAY_MS, protocol.last_exit + DAY_MS)
    lifecycles = {row["symbol"]: Notice(**row) for row in panel["notices"]}
    markets = {symbol: history(panel, symbol) for symbol in panel["data"]}
    universes, weeks, legs, payments = [], [], [], []
    contributions = defaultdict(dict)
    price_clock = {}
    strategies = ("flat", "momentum", "low_basis", "low_funding", "combined")
    min_counts = {}
    for decision, entry, exit_at, members, audits in snapshots(panel, protocol):
        # Price the union once. Signal rankings and position sizes are frozen
        # before requesting any payment marks for a selected position.
        rankings = weights_for(members) if len(members) >= protocol.minimum_members else {}
        chosen = sorted({symbol for group in rankings.values() for symbol in group})
        observed = {symbol: price_leg(symbol, markets[symbol], lifecycles.get(symbol), entry, exit_at, marks) for symbol in chosen}
        min_counts[utc(decision)] = len(members)
        times = {"decision_utc": utc(decision), "entry_utc": utc(entry), "scheduled_exit_utc": utc(exit_at)}
        universes.extend(times | row | {"rank_selected": row["symbol"] in members} for row in audits)
        for symbol, priced in observed.items():
            price_clock[priced["status"]] = price_clock.get(priced["status"], 0) + 1
            payments.extend(times | {"symbol": symbol} | event for event in priced.get("payments", []))
        for strategy in strategies:
            weights = rankings.get(strategy, {})
            for symbol, weight in weights.items():
                priced = observed[symbol]
                legs.append(times | {"symbol": symbol, "strategy": strategy, "weight": weight} |
                            {key: value for key, value in priced.items() if key != "payments"})
            for bps in protocol.costs_bps:
                values = [components(observed[symbol], weight, bps) for symbol, weight in weights.items()]
                for symbol, value in zip(weights, values, strict=True):
                    contributions[strategy, bps, symbol][times["entry_utc"]] = (
                        None if value is None else value["price"] + value["funding"] - value["cost"]
                    )
                incomplete = sum(value is None for value in values)
                sums = {key: None if incomplete else sum(value[key] for value in values)
                        for key in ("price", "funding", "cost", "turnover")}
                weeks.append(times | {
                    "strategy": strategy, "cost_bps": bps, "universe_size": len(members), "target_legs": len(weights),
                    "cancelled_legs": sum(observed[symbol]["status"].startswith("cancelled") for symbol in weights),
                    "early_close_legs": sum(observed[symbol]["status"] == "closed early after notice" for symbol in weights),
                    "unpriced_legs": incomplete,
                    "net_return": None if incomplete else sums["price"] + sums["funding"] - sums["cost"],
                } | sums)
        print(f"Priced {utc(entry)[:10]} with {len(members)} ranked contracts", flush=True)
    if not weeks:
        raise ValueError("no complete weekly decision windows in the panel")
    summaries = {}
    for bps in protocol.costs_bps:
        scored = {strategy: [row for row in weeks if row["strategy"] == strategy and row["cost_bps"] == bps]
                  for strategy in strategies}
        summaries[str(bps)] = {strategy: _summary(rows) for strategy, rows in scored.items()}
        if bps == protocol.costs_bps[0]:
            for strategy in strategies[1:]:
                benchmark = "flat" if strategy == "momentum" else "momentum"
                pairs = [(entry, x["net_return"] - y["net_return"])
                         for entry, (x, y) in enumerate(zip(scored[strategy], scored[benchmark], strict=True))
                         if x["net_return"] is not None and y["net_return"] is not None]
                if pairs:
                    start = protocol.first_entry // DAY_MS
                    statistics.comparison("cross_section", f"{strategy}_vs_{benchmark}", "pilot",
                                          np.array([start + index * protocol.holding_days for index, _ in pairs]),
                                          np.array([value for _, value in pairs]))
    audit = _notice_audit(panel)
    _csv(output / "universe.csv", universes)
    _csv(output / "weekly.csv", weeks)
    _csv(output / "positions.csv", legs)
    _csv(output / "funding.csv", payments)
    _csv(output / "delistings.csv", audit)
    _csv(output / "attribution.csv", _attribution(weeks, contributions))
    comparisons = statistics.statistics()
    for result in comparisons.get("cross_section", {}).values():
        for summary in (result["pooled"], *result["members"].values()):
            summary["paired_weeks"] = summary.pop("paired_days")
            summary["mean_weekly_advantage"] = summary.pop("mean_daily_advantage")
    results = {
        "source": source_revision(), "panel_sha256": hashlib.sha256(content).hexdigest(), "panel_source": panel["source"],
        "protocol": asdict(protocol), "bootstrap": {"block_weeks": stats.bootstrap_days, "seed": stats.seed, "draws": stats.bootstrap_draws},
        "catalog_symbols": panel["catalog_symbol_count"], "fetched_symbols": len(panel["data"]),
        "archives_available": sum(row["status"] == "verified" for row in panel["archives"]),
        "audit_only_symbols": panel["audit_only_symbols"], "members_by_week": min_counts,
        "unique_ranked_members": len({row["symbol"] for row in universes if row["rank_selected"]}),
        "execution_status_by_unique_order": price_clock,
        "payment_mark_counts": {key: sum(row["source"] == key for row in payments)
                                for key in ("observed settlement mark", "hourly mark proxy")},
        "payment_marks": marks.provenance, "notices": audit,
        "strategies": summaries, "comparisons": comparisons,
    }
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vienna cross-section", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    download = subcommands.add_parser("data", help="build and verify the historical panel")
    download.add_argument("--cache", type=Path, default=Path("data/binance"))
    download.add_argument("--output", type=Path, default=Path("runs/universe-panel.json"))
    study = subcommands.add_parser("run", help="replay weekly formation and execution")
    study.add_argument("--cache", type=Path, default=Path("data/binance"))
    study.add_argument("--panel", type=Path, default=Path("runs/universe-panel.json"))
    study.add_argument("--output", type=Path, default=Path("runs/cross-section"))
    args = parser.parse_args(argv)
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    try:
        if args.command == "data":
            build_panel(args.cache, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent, prefix=".vienna-cross-") as temporary:
                working = Path(temporary) / "results"
                working.mkdir()
                run_study(args.panel, args.cache, working)
                working.rename(destination)
    except (OSError, ValueError, KeyError, BadZipFile, ElementTree.ParseError) as error:
        parser.exit(1, f"Vienna cross-section: {error}\n")
    print(destination)
