"""Command-line runner for the laboratory."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .batch import batch_count_views, read_events_jsonl
from .streaming import WindowCounter


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare batch and streaming view counts")
    parser.add_argument("input", type=Path)
    parser.add_argument("--calculation-time", required=True)
    parser.add_argument("--window-seconds", type=int, default=600)
    parser.add_argument("--allowed-lateness", type=int, default=60)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    calculation_time = datetime.fromisoformat(args.calculation_time.replace("Z", "+00:00"))
    events = read_events_jsonl(str(args.input))
    batch = batch_count_views(events, calculation_time, args.window_seconds)
    streaming = WindowCounter(args.window_seconds, args.allowed_lateness)
    errors = []
    for event in events:
        try:
            streaming.process(event)
        except ValueError as error:
            errors.append(str(error))
    if args.checkpoint:
        streaming.save_checkpoint(args.checkpoint)
    result = {
        "batch": batch.to_dict(orient="records"),
        "streaming_at_watermark": [
            {
                "product_id": product_id,
                "view_count": streaming.count(product_id, calculation_time),
            }
            for product_id in sorted(streaming._events)
        ],
        "watermark": streaming.watermark.isoformat() if streaming.watermark else None,
        "metrics": dict(streaming.metrics),
        "errors": errors,
    }
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
