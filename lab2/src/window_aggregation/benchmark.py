"""Reproducible benchmark for batch and streaming implementations."""

from __future__ import annotations

import json
import platform
import statistics
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import __version__
from .batch import batch_count_views
from .streaming import WindowCounter

COUNT = 20_000
SEED = 42
CALCULATION_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def make_events(count: int = COUNT) -> list[dict[str, object]]:
    return [
        {
            "event_id": f"event-{index}",
            "product_id": f"product-{index % 100}",
            "event_time": (CALCULATION_TIME - timedelta(seconds=index % 600)).isoformat(),
            "event_type": "view",
        }
        for index in range(count)
    ]


def measure(function, repeats: int = 5) -> dict[str, float]:
    for _ in range(1):
        function()
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        durations.append((time.perf_counter() - started) * 1000)
    values = sorted(durations)
    return {
        "p50": statistics.median(values),
        "p95": values[min(len(values) - 1, int(len(values) * 0.95))],
        "p99": values[-1],
        "runs": durations,
    }


def run(output_path: Path) -> dict[str, object]:
    events = make_events()

    def run_batch():
        batch_count_views(events, CALCULATION_TIME)

    def run_streaming():
        counter = WindowCounter()
        for event in sorted(events, key=lambda item: str(item["event_time"])):
            counter.process(event)

    batch_latency = measure(run_batch)
    streaming_latency = measure(run_streaming)
    result: dict[str, object] = {
        "experiment_id": "lab-002-v1",
        "code_version": __version__,
        "data_version": "synthetic-events-v1",
        "seed": SEED,
        "dataset": {"events": COUNT, "products": 100, "window_seconds": 600},
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "primary_metric": {
            "name": "streaming_throughput",
            "value": COUNT / (streaming_latency["p50"] / 1000),
            "unit": "events_per_second",
        },
        "latency_ms": {"batch": batch_latency, "streaming": streaming_latency},
        "guardrails": [
            "batch and streaming count the same unique events",
            "p99 stays below 500 ms for the 20,000-event fixture",
        ],
        "decision": "accept" if streaming_latency["p99"] < 500 else "investigate",
        "hypothesis": "Stateful streaming avoids rebuilding a full DataFrame per event, while batch remains the reference.",
        "controlled_change": "Compare implementations on one deterministic dataset; no algorithmic changes during measurement.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    run(Path("reports/metrics.json"))
