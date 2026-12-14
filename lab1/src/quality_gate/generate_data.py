"""Create deterministic example and benchmark JSONL datasets."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


def example_events() -> list[dict[str, Any]]:
    """Return the small five-record teaching dataset."""

    return [
        {
            "event_id": "evt-001",
            "timestamp": "2026-01-01T11:55:00Z",
            "user_id": 17,
            "item_id": 42,
            "event_type": "click",
        },
        {
            "event_id": "evt-002",
            "timestamp": "2026-01-01T11:50:00Z",
            "user_id": 18,
            "item_id": 43,
            "event_type": "view",
            "source_version": "v2",
        },
        {
            "event_id": "evt-001",
            "timestamp": "2026-01-01T11:55:00Z",
            "user_id": 17,
            "item_id": 42,
            "event_type": "click",
        },
        {
            "event_id": "evt-004",
            "timestamp": "2026-01-01T11:40:00Z",
            "user_id": 0,
            "item_id": 11,
            "event_type": "purchase",
        },
        {
            "event_id": "evt-005",
            "timestamp": "2025-12-30T11:00:00Z",
            "user_id": 19,
            "item_id": 44,
            "event_type": "view",
        },
    ]


def benchmark_events(count: int = 10_000, seed: int = 20261112) -> list[dict[str, Any]]:
    """Build a stable mix of accepted, duplicate, range-invalid, and stale events."""

    if count < 4:
        raise ValueError("benchmark count must be at least 4")
    randomizer = random.Random(seed)
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    duplicate_count = count // 10
    range_count = count // 20
    stale_count = count // 20
    unique_count = count - duplicate_count - range_count - stale_count

    events = [
        {
            "event_id": f"bench-{index:06d}",
            "timestamp": (now - timedelta(minutes=randomizer.randint(1, 60)))
            .isoformat()
            .replace("+00:00", "Z"),
            "user_id": index + 1,
            "item_id": index + 10,
            "event_type": randomizer.choice(("view", "click", "purchase")),
        }
        for index in range(unique_count)
    ]
    events.extend(dict(events[index]) for index in range(duplicate_count))
    events.extend(
        {
            "event_id": f"range-{index:06d}",
            "timestamp": "2026-01-01T11:00:00Z",
            "user_id": 0,
            "item_id": index + 1,
            "event_type": "view",
        }
        for index in range(range_count)
    )
    events.extend(
        {
            "event_id": f"stale-{index:06d}",
            "timestamp": "2025-12-30T12:00:00Z",
            "user_id": index + 1,
            "item_id": index + 1,
            "event_type": "view",
        }
        for index in range(stale_count)
    )
    randomizer.shuffle(events)
    return events


def write_jsonl(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        for event in events:
            output_file.write(json.dumps(event, ensure_ascii=False) + "\n")
