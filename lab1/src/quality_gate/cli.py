"""Command-line entry point for the event quality gate."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from .processor import process_jsonl


def _read_max_age(config_path: Path) -> int:
    with config_path.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    hours = config.get("max_age_hours")
    if not isinstance(hours, (int, float)) or isinstance(hours, bool) or hours < 0:
        raise ValueError("config max_age_hours must be a non-negative number")
    return int(hours * 60 * 60)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate JSONL events and quarantine bad records."
    )
    parser.add_argument("input", type=Path, help="input JSONL file")
    parser.add_argument("--accepted", type=Path, default=Path("reports/accepted.jsonl"))
    parser.add_argument("--quarantine", type=Path, default=Path("reports/quarantine.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument(
        "--now", help="fixed ISO 8601 time for reproducible runs; defaults to current UTC"
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        now = (
            datetime.fromisoformat(args.now.replace("Z", "+00:00"))
            if args.now
            else datetime.now(UTC)
        )
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("--now must include a timezone")
        report = process_jsonl(
            input_path=args.input,
            accepted_path=args.accepted,
            quarantine_path=args.quarantine,
            report_path=args.report,
            now=now,
            max_age_seconds=_read_max_age(args.config),
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"quality gate failed: {error}", file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
