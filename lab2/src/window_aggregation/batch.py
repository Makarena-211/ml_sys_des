"""Pandas batch reference implementation."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from .models import InvalidEventError, ViewEvent


def batch_count_views(
    events: list[dict[str, Any]] | list[ViewEvent],
    calculation_time: datetime,
    window_seconds: int = 600,
) -> pd.DataFrame:
    """Count unique views in [calculation_time - window, calculation_time]."""

    if calculation_time.tzinfo is None or calculation_time.utcoffset() is None:
        raise ValueError("calculation_time must be timezone-aware")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    parsed: list[ViewEvent] = []
    for raw in events:
        parsed.append(raw if isinstance(raw, ViewEvent) else ViewEvent.from_dict(raw))
    columns = ["product_id", "view_count"]
    if not parsed:
        return pd.DataFrame(columns=columns).astype({"product_id": "string", "view_count": "int64"})

    lower_bound = calculation_time - timedelta(seconds=window_seconds)
    rows = [
        {"event_id": event.event_id, "product_id": event.product_id, "event_time": event.event_time}
        for event in parsed
        if lower_bound <= event.event_time <= calculation_time
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=columns).astype({"product_id": "string", "view_count": "int64"})
    result = (
        frame.drop_duplicates(subset=["event_id"])
        .groupby("product_id", as_index=False)
        .size()
        .rename(columns={"size": "view_count"})
    )
    result["view_count"] = result["view_count"].astype("int64")
    return result.sort_values("product_id").reset_index(drop=True)


def read_events_jsonl(path: str) -> list[dict[str, Any]]:
    """Read JSONL and expose malformed lines as a domain error."""

    import json
    from pathlib import Path

    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise InvalidEventError(f"line {line_number}: invalid JSON") from error
        if not isinstance(value, dict):
            raise InvalidEventError(f"line {line_number}: event must be an object")
        events.append(value)
    return events
