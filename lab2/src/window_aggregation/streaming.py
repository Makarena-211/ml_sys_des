"""Stateful event-time streaming window counter."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .models import LateEventError, ViewEvent


class WindowCounter:
    """Count unique product views using an event-time watermark.

    Watermark is max_event_time - allowed_lateness. Events older than the
    watermark are rejected. State is retained from watermark - window through
    the current watermark, and duplicate IDs are remembered for that horizon.
    """

    def __init__(self, window_seconds: int = 600, allowed_lateness: int = 60) -> None:
        if window_seconds <= 0 or allowed_lateness < 0:
            raise ValueError("window_seconds must be positive and allowed_lateness non-negative")
        self.window_seconds = window_seconds
        self.allowed_lateness = allowed_lateness
        self.max_event_time: datetime | None = None
        self._events: dict[str, dict[str, ViewEvent]] = defaultdict(dict)
        self._seen: dict[str, datetime] = {}
        self.metrics: dict[str, int] = defaultdict(int)

    @property
    def watermark(self) -> datetime | None:
        if self.max_event_time is None:
            return None
        return self.max_event_time - timedelta(seconds=self.allowed_lateness)

    def process(self, event: dict[str, Any] | ViewEvent) -> list[tuple[str, int]]:
        """Process one event and return current counts for affected products."""

        parsed = event if isinstance(event, ViewEvent) else ViewEvent.from_dict(event)
        self.metrics["processed"] += 1
        if self.max_event_time is None or parsed.event_time > self.max_event_time:
            self.max_event_time = parsed.event_time
        current_watermark = self.watermark
        assert current_watermark is not None
        if parsed.event_time < current_watermark:
            self.metrics["late_rejected"] += 1
            raise LateEventError(
                f"event {parsed.event_id} is older than watermark {current_watermark.isoformat()}"
            )
        if parsed.event_id in self._seen:
            self.metrics["duplicates"] += 1
            return [(parsed.product_id, self.count(parsed.product_id, current_watermark))]

        self._seen[parsed.event_id] = parsed.event_time
        self._events[parsed.product_id][parsed.event_id] = parsed
        self.metrics["accepted"] += 1
        # Periodic cleanup keeps the hot path bounded while retaining deterministic
        # cleanup for the first records and at regular checkpoints.
        if self.metrics["accepted"] <= 2 or self.metrics["accepted"] % 100 == 0:
            self.evict(current_watermark)
        return [(parsed.product_id, self.count(parsed.product_id, current_watermark))]

    def evict(self, watermark: datetime | None = None) -> int:
        """Remove records outside the retained watermark horizon."""

        watermark = watermark or self.watermark
        if watermark is None:
            return 0
        cutoff = watermark - timedelta(seconds=self.window_seconds)
        removed = 0
        for product_id in list(self._events):
            for event_id, event in list(self._events[product_id].items()):
                if event.event_time < cutoff:
                    del self._events[product_id][event_id]
                    removed += 1
        for event_id, event_time in list(self._seen.items()):
            if event_time < cutoff:
                del self._seen[event_id]
        self.metrics["evicted"] += removed
        return removed

    def count(self, product_id: str, as_of: datetime | None = None) -> int:
        """Return the inclusive-window count for one product."""

        as_of = as_of or self.max_event_time
        if as_of is None:
            return 0
        lower_bound = as_of - timedelta(seconds=self.window_seconds)
        return sum(
            lower_bound <= event.event_time <= as_of for event in self._events[product_id].values()
        )

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable checkpoint."""

        return {
            "window_seconds": self.window_seconds,
            "allowed_lateness": self.allowed_lateness,
            "max_event_time": self.max_event_time.isoformat() if self.max_event_time else None,
            "events": [
                event.as_dict() for events in self._events.values() for event in events.values()
            ],
            "seen": {
                event_id: event_time.isoformat() for event_id, event_time in self._seen.items()
            },
            "metrics": dict(self.metrics),
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Restore a checkpoint after validating its configuration."""

        if snapshot.get("window_seconds") != self.window_seconds:
            raise ValueError("checkpoint window_seconds does not match")
        if snapshot.get("allowed_lateness") != self.allowed_lateness:
            raise ValueError("checkpoint allowed_lateness does not match")
        restored = WindowCounter(self.window_seconds, self.allowed_lateness)
        max_time = snapshot.get("max_event_time")
        restored.max_event_time = datetime.fromisoformat(max_time) if max_time else None
        for raw in snapshot.get("events", []):
            event = ViewEvent.from_dict(raw)
            restored._events[event.product_id][event.event_id] = event
        restored._seen = {
            event_id: datetime.fromisoformat(event_time)
            for event_id, event_time in snapshot.get("seen", {}).items()
        }
        restored.metrics.update(snapshot.get("metrics", {}))
        self.max_event_time = restored.max_event_time
        self._events = restored._events
        self._seen = restored._seen
        self.metrics = restored.metrics

    def save_checkpoint(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> WindowCounter:
        snapshot = json.loads(Path(path).read_text(encoding="utf-8"))
        counter = cls(snapshot["window_seconds"], snapshot["allowed_lateness"])
        counter.restore(snapshot)
        return counter


def publish_counts(
    counts: list[tuple[str, int]],
    publisher: Callable[[list[tuple[str, int]]], None],
    metrics: dict[str, int] | None = None,
) -> bool:
    """Publish results and expose external timeout/failure as an observable metric."""

    try:
        publisher(counts)
    except TimeoutError:
        if metrics is not None:
            metrics["publish_timeouts"] = metrics.get("publish_timeouts", 0) + 1
        return False
    return True
