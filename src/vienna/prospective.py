"""Check, rehearse, or score the preregistered prospective research window."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from .prospective_protocol import PROSPECTIVE, REHEARSAL, calendar_status
from .prospective_study import evaluate


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vienna prospective", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="check the registered UTC calendar without fetching market data")
    for name, help_text in (("run", "score the closed, registered window"),
                            ("rehearsal", "exercise the pipeline on November 2026 without a confirmatory decision")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--cache", type=Path, default=Path("data/binance"))
        command.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    status = calendar_status(datetime.now(timezone.utc))
    if args.command == "status":
        print(json.dumps(status, indent=2))
        return
    rehearsal = args.command == "rehearsal"
    if not rehearsal and status["status"] != "calendar_ready_archive_verification_required":
        parser.exit(2, f"Vienna prospective: {status['status']}; earliest expected archive date is "
                       f"{status['earliest_expected_archive_date_utc']} UTC\n")
    window = REHEARSAL if rehearsal else PROSPECTIVE
    default = "prospective-rehearsal" if rehearsal else "prospective"
    destination = (args.output or Path("runs") / default).resolve()
    if destination.exists():
        parser.error(f"output already exists: {destination}")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=".vienna-prospective-") as temporary:
            working = Path(temporary) / "results"
            working.mkdir()
            report = evaluate(window, args.cache, working, rehearsal=rehearsal)
            (working / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            working.rename(destination)
    except (OSError, ValueError, BadZipFile, EOFError) as error:
        parser.exit(1, f"Vienna prospective: {error}\n")
    print(destination)
