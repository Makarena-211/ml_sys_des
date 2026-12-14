"""Локальная диагностика TestClient, без сети и очереди."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.contracts import Settings
from src.service import create_app
from src.store import MemoryFeatureStore
from src.train import train_artifact


def timings(client, payload, count):
    values = []
    for _ in range(count):
        started = perf_counter()
        response = client.post("/predict", json=payload)
        values.append((perf_counter() - started) * 1000)
        assert response.status_code == 200
    return [round(float(np.quantile(values, q)), 3) for q in (0.5, 0.95, 0.99)]


with TemporaryDirectory() as temp:
    root = Path(temp)
    train_artifact(root / "artifacts")
    parity = pd.read_csv("data/parity.csv")
    row = parity.iloc[0]
    payload = {"store_key": str(row.store_key), "amount_rub": float(row.amount_rub),
               "account_age_days": int(row.account_age_days),
               "prior_orders": int(row.prior_orders)}
    store = MemoryFeatureStore({str(row.store_key): int(row.recent_orders_1h)})
    settings = Settings(root / "artifacts", root / "predictions.jsonl")
    app = create_app(settings, store)
    with TestClient(app) as client:
        for _ in range(20):
            assert client.post("/predict", json=payload).status_code == 200
        normal = timings(client, payload, 500)
        store.delay_s = 0.2
        slow = timings(client, payload, 500)
        metrics = client.get("/metrics").text
    lines = (root / "predictions.jsonl").read_text().splitlines()
    print(json.dumps({
        "warmup": 20, "normal_n": 500, "normal_p50_p95_p99_ms": normal,
        "slow_n": 500, "slow_p50_p95_p99_ms": slow,
        "degraded": sum(json.loads(line)["degraded"] for line in lines),
        "cancelled": store.cancelled, "log_rows": len(lines),
        "histogram_count": next(line for line in metrics.splitlines()
                                if line.startswith("antifraud_predict_seconds_count")),
    }, ensure_ascii=False))
