"""Generate the lab dataset: marketplace events and prediction points.

Run from the lab folder: python data/make_data.py. The output is deterministic.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
START = pd.Timestamp("2026-07-01")
SNAPSHOT = pd.Timestamp("2026-10-01")
rng = np.random.default_rng(2026)

rows = []
for u in range(1, 301):
    user = f"u{u:03d}"
    activity = rng.gamma(2.0, 1.5)          # sessions per week
    buyer = rng.beta(2, 8)                  # chance that a cart becomes an order
    t = START + pd.Timedelta(hours=float(rng.uniform(0, 72)))
    while t < SNAPSHOT:
        views = 1 + rng.poisson(3)
        for k in range(views):
            rows.append((user, t + pd.Timedelta(minutes=2 * k), "view", 0.0))
        if rng.random() < 0.35:
            cart_time = t + pd.Timedelta(minutes=2 * views + 1)
            rows.append((user, cart_time, "cart", 0.0))
            if rng.random() < buyer * 3:
                order_time = cart_time + pd.Timedelta(hours=float(rng.exponential(30)))
                rows.append((user, order_time, "order", float(rng.integers(15, 120) * 100)))
        t += pd.Timedelta(days=float(rng.exponential(7 / activity)))

events = pd.DataFrame(rows, columns=["user_id", "event_time", "event_type", "amount"])
# Most events arrive within minutes, some are delayed by hours (mobile app offline, batch export).
delay_min = np.where(rng.random(len(events)) < 0.9, rng.exponential(3, len(events)), rng.uniform(60, 360, len(events)))
events["ingested_at"] = events["event_time"] + pd.to_timedelta(delay_min, unit="min")
events = events[events["event_time"] < SNAPSHOT].copy()
events["event_time"] = events["event_time"].dt.floor("s")
events["ingested_at"] = events["ingested_at"].dt.floor("s")
events = events.sort_values(["event_time", "user_id"]).reset_index(drop=True)
events.insert(0, "event_id", [f"e{i:06d}" for i in range(1, len(events) + 1)])

points = []
for user in sorted(events["user_id"].unique()):
    for _ in range(4):
        moment = START + pd.Timedelta(days=30) + pd.Timedelta(minutes=int(rng.integers(0, 61 * 24 * 60)))
        points.append((user, moment))
points = pd.DataFrame(points, columns=["user_id", "prediction_time"]).drop_duplicates()
points = points.sort_values(["prediction_time", "user_id"]).reset_index(drop=True)

events.to_csv(OUT / "events.csv", index=False)
points.to_csv(OUT / "prediction_points.csv", index=False)
print(len(events), "events,", len(points), "prediction points")

# A dataset built by a hurried colleague. It contains three typical mistakes for the audit task:
# 1) views, carts and the last order are taken from all events with event_time <= prediction_time,
#    ignoring when the events arrived;
# 2) orders_30d is counted for the 30 days before the export date instead of the prediction time;
# 3) rows with an open label window are kept with label 0.
joined = points.merge(events, on="user_id", how="left")
age = joined["prediction_time"] - joined["event_time"]
past = (joined["event_time"] <= joined["prediction_time"]) & (age <= pd.Timedelta(days=7))
key = ["user_id", "prediction_time"]
naive = points.set_index(key)
naive["views_7d"] = joined[past & (joined["event_type"] == "view")].groupby(key).size()
naive["carts_7d"] = joined[past & (joined["event_type"] == "cart")].groupby(key).size()
recent = joined["event_time"] > SNAPSHOT - pd.Timedelta(days=30)
naive["orders_30d"] = joined[recent & (joined["event_type"] == "order")].groupby(key).size()
before = joined[(joined["event_type"] == "order") & (joined["event_time"] < joined["prediction_time"])]
last = before.groupby(key)["event_time"].max()
naive["days_since_last_order"] = (last.index.get_level_values("prediction_time") - last).dt.total_seconds() / 86400
window = (joined["event_type"] == "order") & (joined["event_time"] > joined["prediction_time"]) & (
    joined["event_time"] <= joined["prediction_time"] + pd.Timedelta(days=7))
naive["label"] = joined[window].groupby(key).size().gt(0)
naive = naive.reset_index()
for column in ["views_7d", "carts_7d", "orders_30d"]:
    naive[column] = naive[column].fillna(0).astype(int)
naive["label"] = naive["label"].astype("boolean").fillna(False).astype(int)
naive["days_since_last_order"] = naive["days_since_last_order"].round(6)
naive.to_csv(OUT / "suspicious_dataset.csv", index=False)
print(len(naive), "rows in suspicious_dataset.csv")
