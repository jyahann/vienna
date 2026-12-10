"""Produce matched execution-cost and maker-fill diagnostics from public samples."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .maker_data import DAYS, GRID, LATENCY, MARKOUT, MAX_BOOK_AGE, SECOND, SIZES, WAIT, read_windows
from .maker_replay import EPSILON, MAKER_FEE_BPS, MODES, TAKER_FEE_BPS, replay
from .micro_data import utc_day_start
from .protocol import source_revision


def _sample(job: tuple[Path, str, str]) -> tuple[dict, list, list]:
    cache, day, symbol = job
    books, book_source = read_windows(cache, symbol, day, "book_snapshot_5")
    trades, trade_source = read_windows(cache, symbol, day, "trades")
    start = utc_day_start(day) * 1000
    gaps = set(trade_source["trade_id_gap_windows_us"])
    results, fills = [], []
    for decision in range(start + GRID, start + 86_400 * SECOND, GRID):
        for side in ("buy", "sell"):
            rows, matches = replay(books.get(decision, []), trades.get(decision, []), decision, side, SIZES[symbol])
            common = {"day": day, "symbol": symbol, "trade_id_gap": decision in gaps}
            results.extend(common | row for row in rows)
            fills.extend(common | fill for fill in matches)
    print(f"Replayed {symbol} on {day}", flush=True)
    return {"day": day, "symbol": symbol, "book": book_source, "trades": trade_source}, results, fills


def _summarize(groups: list[dict], *, clean_only: bool) -> dict:
    matched = defaultdict(dict)
    for row in groups:
        key = row["day"], row["symbol"], row["decision_us"], row["side"]
        matched[key][row["mode"]] = row
    pairs = [group for group in matched.values() if not clean_only or not group[MODES[0]]["trade_id_gap"]]
    common = [group for group in pairs if all(row.get("cost_bps") is not None for row in group.values())]
    summary = {"attempts": len(pairs), "common_priced_attempts": len(common), "modes": {}}
    if not common:
        return summary
    baseline = np.array([group[MODES[0]]["cost_bps"] for group in common])
    baseline_price = np.array([group[MODES[0]]["price_cost_bps"] for group in common])
    for strategy in MODES:
        selected = [group[strategy] for group in common]
        posted = [row for row in selected if row["status"] == "posted"]
        costs = np.array([row["cost_bps"] for row in selected])
        spread = costs - baseline
        price_spread = np.array([row["price_cost_bps"] for row in selected]) - baseline_price
        marked = [(row["markout_qty"] * row["limit"], row["markout_bps"]) for row in selected if row["markout_bps"] is not None]
        total_marked = sum(amount for amount, _ in marked)
        summary["modes"][strategy] = {
            "posted": len(posted), "any_maker_fill": sum(row["maker_qty"] > EPSILON for row in posted),
            "full_maker_fill": sum(row["target_qty"] - row["maker_qty"] <= EPSILON for row in posted),
            "mean_maker_fraction_of_target": float(np.mean([row["maker_qty"] / row["target_qty"] for row in selected])),
            "mean_cost_bps": float(costs.mean()), "mean_delta_to_taker_bps": float(spread.mean()),
            "mean_price_delta_to_taker_bps": float(price_spread.mean()),
            "mean_fee_delta_to_taker_bps": float((spread - price_spread).mean()),
            "median_delta_to_taker_bps": float(np.median(spread)), "p90_delta_to_taker_bps": float(np.quantile(spread, 0.9)),
            "share_cheaper_than_taker": float(np.mean(spread < -EPSILON)),
            "maker_markout_notional_coverage": total_marked / sum(row["maker_notional"] for row in selected) if marked else None,
            "one_second_maker_markout_bps": sum(amount * markout for amount, markout in marked) / total_marked if marked else None,
        }
    return summary


def _export_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def run(cache: Path, output: Path, workers: int) -> None:
    sources, orders, fills = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for source, sample_orders, sample_fills in pool.map(_sample, product((cache,), DAYS, SIZES)):
            sources.append(source)
            orders.extend(sample_orders)
            fills.extend(sample_fills)
    scopes = {"all": orders} | {symbol: [row for row in orders if row["symbol"] == symbol] for symbol in SIZES}
    metrics = {
        "source": source_revision(), "dates_utc": DAYS, "sizes": SIZES, "order_interval_us": GRID,
        "latency_us": LATENCY, "wait_us": WAIT, "markout_us": MARKOUT, "max_quote_age_us": MAX_BOOK_AGE,
        "maker_fee_bps": MAKER_FEE_BPS, "taker_fee_bps": TAKER_FEE_BPS, "sources": sources,
        "statuses": dict(Counter(row["status"] for row in orders if row["mode"] == "trades_only")),
        "all_observed": {scope: _summarize(rows, clean_only=False) for scope, rows in scopes.items()},
        "consecutive_trade_ids": {scope: _summarize(rows, clean_only=True) for scope, rows in scopes.items()},
        "by_day": {day: _summarize([row for row in orders if row["day"] == day], clean_only=False) for day in DAYS},
    }
    _export_csv(output / "orders.csv", orders)
    _export_csv(output / "maker-fills.csv", fills)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vienna maker", description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/binance"))
    parser.add_argument("--output", type=Path, default=Path("runs/maker"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args(argv)
    destination = args.output.resolve()
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".vienna-maker-") as temp:
            output = Path(temp) / "results"
            output.mkdir()
            run(args.cache, output, args.workers)
            output.rename(destination)
    except (ValueError, OSError, EOFError) as error:
        parser.exit(1, f"Vienna maker: {error}\n")
    print(destination)
