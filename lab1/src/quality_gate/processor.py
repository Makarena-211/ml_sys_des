"""Process JSONL records and write accepted, quarantined, and metric outputs."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from .models import validate_event

ERROR_GROUPS = ("schema", "range", "uniqueness", "freshness")
DedupeStrategy = Literal["set", "list"]


def _utc_iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _atomic_temp_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    return Path(temp_name)


def _write_json_line(file: Any, value: Any) -> None:
    file.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def _already_seen_and_remember(
    event_id: str,
    accepted_ids: set[str] | list[str],
    strategy: DedupeStrategy,
) -> bool:
    """Return whether an ID was accepted before, recording it if it is new."""

    if strategy == "set":
        if event_id in accepted_ids:
            return True
        assert isinstance(accepted_ids, set)
        accepted_ids.add(event_id)
        return False

    assert isinstance(accepted_ids, list)
    if event_id in accepted_ids:
        return True
    accepted_ids.append(event_id)
    return False


def process_jsonl(
    input_path: Path,
    accepted_path: Path,
    quarantine_path: Path,
    report_path: Path,
    now: datetime,
    max_age_seconds: int = 24 * 60 * 60,
    dedupe_strategy: DedupeStrategy = "set",
) -> dict[str, Any]:
    """Validate every input line and publish three output files."""

    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    if max_age_seconds < 0:
        raise ValueError("max_age_seconds must not be negative")
    if dedupe_strategy not in {"set", "list"}:
        raise ValueError(f"unknown dedupe strategy: {dedupe_strategy}")

    paths = [
        input_path.resolve(),
        accepted_path.resolve(),
        quarantine_path.resolve(),
        report_path.resolve(),
    ]
    if len(set(paths)) != len(paths):
        raise ValueError("input, accepted, quarantine, and report paths must be different")

    # Remove a previous report first so a failed run cannot leave a stale success marker.
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.unlink(missing_ok=True)

    temp_paths: list[Path] = []
    processed = 0
    accepted = 0
    quarantined = 0
    group_counts: Counter[str] = Counter()
    accepted_ids: set[str] | list[str] = set() if dedupe_strategy == "set" else []

    try:
        accepted_temp = _atomic_temp_path(accepted_path)
        quarantine_temp = _atomic_temp_path(quarantine_path)
        report_temp = _atomic_temp_path(report_path)
        temp_paths.extend((accepted_temp, quarantine_temp, report_temp))

        with (
            input_path.open("r", encoding="utf-8") as source,
            accepted_temp.open("w", encoding="utf-8") as accepted_file,
            quarantine_temp.open("w", encoding="utf-8") as quarantine_file,
        ):
            for line_number, raw_line in enumerate(source, start=1):
                processed += 1
                raw_record = raw_line.rstrip("\r\n")
                try:
                    decoded = json.loads(raw_record)
                except json.JSONDecodeError:
                    _write_json_line(
                        quarantine_file,
                        {
                            "event": raw_record,
                            "reasons": ["schema:invalid_json"],
                            "line": line_number,
                        },
                    )
                    quarantined += 1
                    group_counts["schema"] += 1
                    continue

                event, reasons = validate_event(decoded, now, max_age_seconds)
                if not reasons and event is not None:
                    if _already_seen_and_remember(event.event_id, accepted_ids, dedupe_strategy):
                        reasons = ["uniqueness:duplicate_event_id"]

                if reasons:
                    _write_json_line(quarantine_file, {"event": decoded, "reasons": reasons})
                    quarantined += 1
                    affected_groups = {reason.split(":", maxsplit=1)[0] for reason in reasons}
                    for group in affected_groups:
                        group_counts[group] += 1
                    continue

                assert event is not None
                _write_json_line(accepted_file, event.model_dump(mode="json"))
                accepted += 1

        error_counts = {group: int(group_counts[group]) for group in ERROR_GROUPS}
        error_shares = {
            group: (error_counts[group] / processed if processed else 0.0) for group in ERROR_GROUPS
        }
        report = {
            "processed": processed,
            "accepted": accepted,
            "quarantined": quarantined,
            "rejected_share": quarantined / processed if processed else 0.0,
            "error_counts": error_counts,
            "error_shares": error_shares,
            "now": _utc_iso(now.astimezone(now.tzinfo)),
            "max_age_seconds": max_age_seconds,
        }
        with report_temp.open("w", encoding="utf-8") as report_file:
            json.dump(report, report_file, ensure_ascii=False, indent=2)
            report_file.write("\n")

        os.replace(accepted_temp, accepted_path)
        os.replace(quarantine_temp, quarantine_path)
        os.replace(report_temp, report_path)
        return report
    except (OSError, UnicodeError, ValueError):
        report_path.unlink(missing_ok=True)
        raise
    finally:
        for temp_path in temp_paths:
            temp_path.unlink(missing_ok=True)
