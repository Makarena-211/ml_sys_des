from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from window_aggregation.batch import batch_count_views
from window_aggregation.models import InvalidEventError, LateEventError
from window_aggregation.streaming import WindowCounter, publish_counts

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def event(event_id: str, minute: int, product: str = "item-42") -> dict[str, object]:
    return {
        "event_id": event_id,
        "product_id": product,
        "event_time": (NOW - timedelta(minutes=minute)).isoformat(),
        "event_type": "view",
    }


def test_batch_reference_counts_unique_views_with_inclusive_boundaries() -> None:
    rows = [event("at-lower", 10), event("at-now", 0), event("at-lower", 10)]
    result = batch_count_views(rows, NOW)
    assert result.to_dict(orient="records") == [{"product_id": "item-42", "view_count": 2}]


def test_streaming_is_order_independent_and_deduplicates() -> None:
    rows = [event("view-1", 2), event("view-2", 1), event("view-3", 0)]
    counter = WindowCounter(600, 60)
    for row in [rows[0], rows[2], rows[1], rows[1]]:
        counter.process(row)
    assert counter.count("item-42") == 3
    assert counter.metrics["duplicates"] == 1


def test_late_event_policy_rejects_before_watermark() -> None:
    counter = WindowCounter(600, 60)
    counter.process(event("new", 0))
    with pytest.raises(LateEventError):
        counter.process(event("late", 2))
    assert counter.metrics["late_rejected"] == 1


def test_late_boundary_is_accepted() -> None:
    counter = WindowCounter(600, 60)
    counter.process(event("new", 0))
    boundary = event("boundary", 1)
    counter.process(boundary)
    assert counter.metrics["accepted"] == 2


def test_state_is_evicted_after_watermark_moves() -> None:
    counter = WindowCounter(600, 60)
    counter.process(event("old", 12))
    counter.process(event("advance", 0))
    assert counter.metrics["evicted"] == 1
    assert counter.count("item-42") == 1


def test_invalid_input_does_not_mutate_state() -> None:
    counter = WindowCounter()
    with pytest.raises(InvalidEventError):
        counter.process({"event_id": "broken"})
    assert counter.metrics == {}
    assert counter.snapshot()["events"] == []


def test_checkpoint_restore_preserves_results(tmp_path) -> None:
    counter = WindowCounter()
    counter.process(event("one", 2))
    checkpoint = tmp_path / "state.json"
    counter.save_checkpoint(checkpoint)
    restored = WindowCounter.load_checkpoint(checkpoint)
    restored.process(event("two", 1))
    assert restored.count("item-42") == counter.count("item-42") + 1


def test_timeout_dependency_is_visible_and_state_remains_usable() -> None:
    counter = WindowCounter()
    counter.process(event("one", 1))

    def timeout(_):
        raise TimeoutError("publisher timeout")

    assert publish_counts([("item-42", 1)], timeout, counter.metrics) is False
    assert counter.metrics["publish_timeouts"] == 1
    assert counter.count("item-42") == 1


def test_empty_batch_is_well_formed() -> None:
    result = batch_count_views([], NOW)
    assert list(result.columns) == ["product_id", "view_count"]
    assert result.empty


def test_corrupt_json_is_explicit() -> None:
    from window_aggregation.batch import read_events_jsonl

    # This is a failure-path check without network, clocks, or hidden fallback.
    path = "/tmp/lab2-corrupt.jsonl"
    with open(path, "w", encoding="utf-8") as output:
        output.write("{broken\n")
    with pytest.raises(InvalidEventError, match="invalid JSON"):
        read_events_jsonl(path)


@given(st.lists(st.integers(min_value=0, max_value=30), min_size=1, max_size=20))
def test_property_unique_events_are_counted_once(offsets: list[int]) -> None:
    rows = [event(f"generated-{index}", offset % 10) for index, offset in enumerate(offsets)]
    counter = WindowCounter(600, 60)
    for row in sorted(rows, key=lambda value: str(value["event_time"])):
        counter.process(row)
    assert counter.count("item-42") == len(rows)
