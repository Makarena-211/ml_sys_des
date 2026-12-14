"""Generate the parity report and a service-error diagnosis."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

try:
    from .parity import batch_features, compare, load, parity_report
except ImportError:
    from parity import batch_features, compare, load, parity_report

ROOT = Path(__file__).resolve().parents[1]


def run() -> dict:
    events, items, requests, vocab, online = load(ROOT / "data")
    offline = batch_features(events, items, requests, vocab)
    report = parity_report(offline, online)
    diagnostics = defaultdict(lambda: {"count": 0, "examples": []})
    request_rows = requests.set_index("request_id").to_dict("index")
    for request_id, offline_features in offline.items():
        for field, left, right in compare(offline_features, online.get(request_id, {})):
            key = {
                "price_rub": "5.1 price scaled by 100",
                "views_24h": "5.0 eu-1 duplicate delivery counted",
                "views_cat_24h": "5.0 eu-1 duplicate delivery counted",
                "category": "5.0 eu-1 unknown category not mapped to OTHER",
            }.get(field, field)
            item = diagnostics[key]
            item["count"] += 1
            if len(item["examples"]) < 5:
                item["examples"].append(
                    {
                        "request_id": request_id,
                        "app_version": str(request_rows[request_id]["app_version"]),
                        "node": request_rows[request_id]["node"],
                        "field": field,
                        "offline": left,
                        "online": right,
                    }
                )
    report["diagnosis"] = dict(diagnostics)
    report_path = ROOT / "reports/parity.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
