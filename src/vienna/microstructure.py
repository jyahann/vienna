"""Inventory and study transactions around perpetual futures funding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import BadZipFile

from .inventory import DEFAULT_SYMBOLS
from .market import _write_atomic
from .micro_inventory import SAMPLE_WINDOWS, daily_inventory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vienna microstructure", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    catalog = subcommands.add_parser("inventory", help="list daily archives and their checksums")
    catalog.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    catalog.add_argument("--start")
    catalog.add_argument("--end")
    catalog.add_argument("--output", type=Path, default=Path("runs/microstructure-inventory.json"))
    study = subcommands.add_parser("run", help="compare funding and matched control windows")
    study.add_argument("--inventory", type=Path, default=Path("runs/microstructure-inventory.json"))
    study.add_argument("--cache", type=Path, default=Path("data/binance"))
    study.add_argument("--quote-cache", type=Path, default=Path("data/microstructure"))
    study.add_argument("--output", type=Path, default=Path("runs/funding-microstructure"))
    args = parser.parse_args(argv)
    if args.command == "run":
        from .micro_study import run_study

        destination = args.output.resolve()
        if destination.exists():
            parser.error(f"output already exists: {destination}")
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent, prefix=".vienna-micro-") as temporary:
                working = Path(temporary) / "results"
                working.mkdir()
                run_study(args.inventory, args.cache, args.quote_cache, working)
                working.rename(destination)
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            parser.exit(1, f"Vienna microstructure: {error}\n")
        print(destination)
        return
    if bool(args.start) != bool(args.end):
        parser.error("provide both --start and --end for a custom date range")
    windows = {"custom": (args.start, args.end)} if args.start else SAMPLE_WINDOWS
    try:
        result = daily_inventory(tuple(dict.fromkeys(args.symbols)), windows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(args.output, (json.dumps(result, indent=2) + "\n").encode())
    except (OSError, ValueError, ElementTree.ParseError) as error:
        parser.exit(1, f"Vienna microstructure: {error}\n")
    print(args.output)
