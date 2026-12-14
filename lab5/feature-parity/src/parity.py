"""Offline-online feature parity for a small marketplace feature service."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

MOSCOW = timezone(timedelta(hours=3))
FLOAT_FIELDS = {"minutes_since_last_view", "price_rub", "hour_sin", "hour_cos"}
FIELDS = [
    "views_24h",
    "views_cat_24h",
    "minutes_since_last_view",
    "price_rub",
    "category",
    "hour_sin",
    "hour_cos",
]


def parse_ts(value: datetime | str | pd.Timestamp) -> datetime:
    """Parse an ISO timestamp and normalize it to UTC."""

    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _category(value: Any, vocab: set[str]) -> str:
    return str(value) if value in vocab else "OTHER"


def make_features(user_events, item, as_of, vocab):
    """Build all online features from supplied values only.

    The event window is inclusive at ``as_of - 24h`` and exclusive at
    ``as_of``. Duplicate deliveries are removed by event_id.
    """

    as_of_utc = parse_ts(as_of)
    lower_bound = as_of_utc - timedelta(hours=24)
    item_category = _category(item.get("category"), set(vocab))
    eligible: dict[str, dict[str, Any]] = {}
    for event in user_events:
        event_id = event.get("event_id")
        if event_id in eligible:
            continue
        event_time = parse_ts(event["event_time"])
        ingested_at = parse_ts(event["ingested_at"])
        if not (event_time < as_of_utc and ingested_at <= as_of_utc):
            continue
        if event.get("event_type", "view") != "view":
            continue
        eligible[event_id] = {
            **event,
            "event_time": event_time,
            "ingested_at": ingested_at,
        }

    all_views = list(eligible.values())
    views = [
        event for event in all_views if lower_bound <= event["event_time"] < as_of_utc
    ]
    minutes = None
    if all_views:
        last_view = max(event["event_time"] for event in all_views)
        minutes = (as_of_utc - last_view).total_seconds() / 60.0
    hour = as_of_utc.astimezone(MOSCOW).hour
    angle = 2.0 * math.pi * hour / 24.0
    category_views = sum(
        _category(event.get("category"), set(vocab)) == item_category for event in views
    )
    return {
        "views_24h": len(views),
        "views_cat_24h": category_views,
        "minutes_since_last_view": minutes,
        "price_rub": float(item["price_rub"]),
        "category": item_category,
        "hour_sin": math.sin(angle),
        "hour_cos": math.cos(angle),
    }


def load(data_dir):
    data_dir = Path(data_dir)
    events = pd.read_csv(data_dir / "events.csv")
    items = pd.read_csv(data_dir / "items.csv")
    requests = pd.read_csv(data_dir / "requests.csv", dtype={"app_version": str})
    vocab = set(json.loads((data_dir / "vocab.json").read_text())["category"])
    online = {}
    with (data_dir / "online_log.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            online[row["request_id"]] = row["features"]
    return events, items, requests, vocab, online


def batch_features(events, items, requests, vocab):
    """Build the offline feature dictionary for every request."""

    by_user = {
        user: group.to_dict("records") for user, group in events.groupby("user_id")
    }
    item_by_id = items.set_index("item_id").to_dict("index")
    return {
        request.request_id: make_features(
            by_user.get(request.user_id, []),
            item_by_id[request.item_id],
            request.as_of,
            vocab,
        )
        for request in requests.itertuples()
    }


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _values_equal(field: str, left: Any, right: Any, atol: float, rtol: float) -> bool:
    if _is_missing(left) or _is_missing(right):
        return _is_missing(left) and _is_missing(right)
    if field in FLOAT_FIELDS:
        if (
            isinstance(left, float)
            and math.isnan(left)
            or isinstance(right, float)
            and math.isnan(right)
        ):
            return False
        if (
            isinstance(left, float)
            and math.isinf(left)
            or isinstance(right, float)
            and math.isinf(right)
        ):
            return left == right
        return math.isclose(float(left), float(right), rel_tol=rtol, abs_tol=atol)
    return left == right


def compare(offline, online, atol=1e-6, rtol=1e-5):
    """Return ``(field, offline_value, online_value)`` for every mismatch."""

    mismatches = []
    for field in set(offline) | set(online):
        left = offline.get(field, "")
        right = online.get(field, "")
        if not _values_equal(field, left, right, atol, rtol):
            mismatches.append((field, left, right))
    return sorted(
        mismatches,
        key=lambda value: FIELDS.index(value[0]) if value[0] in FIELDS else value[0],
    )


def parity_report(offline, online, atol=1e-6, rtol=1e-5):
    """Summarize request-level and feature-level offline-online mismatches."""

    requests = len(offline)
    mismatches_by_field: dict[str, int] = {}
    max_abs_error = {field: 0.0 for field in FLOAT_FIELDS}
    examples = []
    mismatched_requests = 0
    for request_id in offline:
        mismatches = compare(
            offline[request_id], online.get(request_id, {}), atol, rtol
        )
        if mismatches:
            mismatched_requests += 1
        for field, left, right in mismatches:
            mismatches_by_field[field] = mismatches_by_field.get(field, 0) + 1
            if (
                field in FLOAT_FIELDS
                and isinstance(left, (int, float))
                and isinstance(right, (int, float))
                and math.isfinite(float(left))
                and math.isfinite(float(right))
            ):
                max_abs_error[field] = max(
                    max_abs_error[field], abs(float(left) - float(right))
                )
            if len(examples) < 10:
                examples.append(
                    {
                        "request_id": request_id,
                        "field": field,
                        "offline": left,
                        "online": right,
                    }
                )
    return {
        "requests": requests,
        "mismatched_requests": mismatched_requests,
        "mismatches_by_field": dict(sorted(mismatches_by_field.items())),
        "max_abs_error": max_abs_error,
        "examples": examples,
    }
