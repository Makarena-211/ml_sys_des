"""Run a reproducible comparison of set and list duplicate tracking."""

from __future__ import annotations

import json
import platform
import statistics
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .generate_data import benchmark_events, write_jsonl
from .processor import process_jsonl

EVENT_COUNT = 10_000
SEED = 20261112
NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
WARMUP_RUNS = 1
MEASURED_RUNS = 3


def _run_once(input_path: Path, output_dir: Path, strategy: str) -> tuple[float, dict[str, Any]]:
    started_at = time.perf_counter()
    report = process_jsonl(
        input_path=input_path,
        accepted_path=output_dir / f"{strategy}-accepted.jsonl",
        quarantine_path=output_dir / f"{strategy}-quarantine.jsonl",
        report_path=output_dir / f"{strategy}-report.json",
        now=NOW,
        dedupe_strategy=strategy,  # type: ignore[arg-type]
    )
    elapsed_seconds = time.perf_counter() - started_at
    return elapsed_seconds, report


def run_benchmark(output_path: Path) -> dict[str, Any]:
    """Run warmups and measured full-pipeline runs for each dedupe strategy."""

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="quality-gate-benchmark-") as temp_dir:
        temporary_dir = Path(temp_dir)
        temporary_dataset = temporary_dir / "benchmark.jsonl"
        write_jsonl(temporary_dataset, benchmark_events(EVENT_COUNT, SEED))
        for strategy in ("set", "list"):
            for _ in range(WARMUP_RUNS):
                _run_once(temporary_dataset, temporary_dir, strategy)

            durations: list[float] = []
            last_report: dict[str, Any] = {}
            for _ in range(MEASURED_RUNS):
                elapsed, last_report = _run_once(temporary_dataset, temporary_dir, strategy)
                durations.append(elapsed)
            results[strategy] = {
                "seconds_per_run": durations,
                "median_seconds": statistics.median(durations),
                "events_per_second_median": EVENT_COUNT / statistics.median(durations),
                "report": last_report,
            }

    set_median = results["set"]["median_seconds"]
    list_median = results["list"]["median_seconds"]
    results["comparison"] = {
        "faster_strategy": "set" if set_median <= list_median else "list",
        "set_speedup_over_list": list_median / set_median if set_median else None,
        "decision": "Keep set for expected constant-time membership and simpler scaling.",
    }
    report = {
        "experiment": "duplicate_tracking_set_vs_list",
        "code_version": __version__,
        "data_version": "generated-v1",
        "dataset": {
            "path": "generated in temporary directory",
            "events": EVENT_COUNT,
            "seed": SEED,
            "generation": "8000 unique valid, 1000 duplicate, 500 range-invalid, 500 stale; shuffled",
        },
        "configuration": {
            "now": NOW.isoformat().replace("+00:00", "Z"),
            "max_age_seconds": 86400,
            "warmup_runs_per_strategy": WARMUP_RUNS,
            "measured_runs_per_strategy": MEASURED_RUNS,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "expected_effect": "set membership should scale better as accepted IDs grow; output counts must match.",
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        quality_report = json.loads(output_path.read_text(encoding="utf-8"))
    else:
        quality_report = results["set"]["report"]
    quality_report["experiment"] = report
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(quality_report, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")
    return report


def main() -> int:
    root = Path.cwd()
    report = run_benchmark(root / "reports/metrics.json")
    print(json.dumps(report["results"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
