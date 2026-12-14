"""Расчёт памяти LLM и фильтрация профилей по ограничениям упражнения."""

from __future__ import annotations

import csv
import math
from pathlib import Path

GB = 1_000_000_000
GIB = 1024**3


def estimate_kv_bytes(layers: int, kv_heads: int, head_dim: int,
                      tokens: int, bytes_per_value: int, requests: int = 1) -> int:
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per_value * requests


def build_report(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    capacity_gib = 24 - 3
    bf16_weights_gib = 7_000_000_000 * 2 / GIB
    kv_one_gib = estimate_kv_bytes(32, 8, 128, 4096, 2) / GIB
    bf16_requests = math.floor((capacity_gib - bf16_weights_gib) / kv_one_gib)
    int8_weights_gib = 7_000_000_000 / GIB
    int8_reserved_gib = 0.5
    int8_requests = math.floor(
        (capacity_gib - int8_weights_gib - int8_reserved_gib) / kv_one_gib
    )

    profiles = [
        ("A", "bf16", 8, .45, 28, 220, .1),
        ("B", "bf16", 12, .70, 34, 310, .2),
        ("C", "bf16", 14, 1.10, 52, 380, .2),
        ("D", "int8", 24, .76, 38, 430, .3),
        ("E", "int8", 28, .79, 39, 450, .8),
    ]
    rows = []
    for name, precision, concurrency, ttft, interval, throughput, errors in profiles:
        max_requests = bf16_requests if precision == "bf16" else int8_requests
        reasons = []
        if concurrency > max_requests:
            reasons.append("memory")
        if ttft > .8:
            reasons.append("TTFT")
        if interval > 40:
            reasons.append("TPOT")
        if errors > .5:
            reasons.append("errors")
        if throughput < 250:
            reasons.append("throughput")
        rows.append({"profile": name, "precision": precision,
                     "concurrency": concurrency, "max_by_memory": max_requests,
                     "p95_TTFT_s": ttft, "p95_TPOT_ms": interval,
                     "output_tokens_s": throughput, "errors_pct": errors,
                     "eligible": not reasons, "rejected_by": ";".join(reasons) or "—"})

    csv_path = output / "capacity.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    moe_total = 2 + 8 * 5
    moe_active = 2 + 2 * 5
    moe_gib = moe_total * 1_000_000_000 * 2 / GIB
    return {
        "bf16_weights_gb": 14,
        "bf16_weights_gib": bf16_weights_gib,
        "kv_per_request_gib": kv_one_gib,
        "kv_per_request_gib_exact_bytes": estimate_kv_bytes(32, 8, 128, 4096, 2),
        "bf16_memory_request_limit": bf16_requests,
        "int8_weights_gb": 7,
        "int8_weights_gib": int8_weights_gib,
        "int8_reserve_gib": int8_reserved_gib,
        "int8_memory_request_limit": int8_requests,
        "profile_rows": rows,
        "chosen_int8_valid": "D",
        "chosen_if_int8_rejected": "B",
        "moe_total_params_b": moe_total,
        "moe_active_params_b": moe_active,
        "moe_all_weights_gib": moe_gib,
        "moe_min_24gib_devices": math.ceil(moe_gib / 24),
    }


if __name__ == "__main__":
    import json
    root = Path(__file__).parent
    values = build_report(root / "reports")
    (root / "reports" / "calculations.json").write_text(
        json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(values, indent=2, ensure_ascii=False))
