"""Inventory and study transactions around perpetual futures funding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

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
    args = parser.parse_args(argv)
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
