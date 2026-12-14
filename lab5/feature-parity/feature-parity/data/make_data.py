"""Generate lab data: events, items, requests and the feature log of a (simulated) online service.

Run from the lab folder: python data/make_data.py. Output is deterministic.
The online log contains seeded discrepancies; their ground truth is NOT stored here on purpose.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(404)
START = pd.Timestamp("2026-09-01", tz="UTC")
END = pd.Timestamp("2026-09-15", tz="UTC")
CATEGORIES = ["кроссовки", "кеды", "ботинки", "сандалии", "сумки"]
NEW_CATEGORIES = ["термоноски"]  # appeared after training

items = pd.DataFrame({
    "item_id": [f"p{i:03d}" for i in range(1, 201)],
    "category": [CATEGORIES[i % 5] if i <= 190 else NEW_CATEGORIES[0] for i in range(1, 201)],
    "price_rub": np.round(rng.uniform(500, 15000, 200), 2),
})

rows = []
for u in range(1, 121):
    t = START + pd.Timedelta(hours=float(rng.uniform(0, 48)))
    while t < END:
        for _ in range(1 + rng.poisson(4)):
            item = items.iloc[rng.integers(0, 200)]
            rows.append((f"u{u:03d}", t, "view", item.item_id, item.category))
            t += pd.Timedelta(minutes=float(rng.exponential(3)))
        t += pd.Timedelta(hours=float(rng.exponential(30)))
events = pd.DataFrame(rows, columns=["user_id", "event_time", "event_type", "item_id", "category"])
events = events[events.event_time < END].copy()
late = rng.random(len(events)) < 0.1
delay = np.where(late, rng.uniform(5, 120, len(events)), rng.uniform(0, 1, len(events)))
events["ingested_at"] = events.event_time + pd.to_timedelta(delay, unit="min")
events["event_time"] = events.event_time.dt.floor("s")
events["ingested_at"] = events.ingested_at.dt.floor("s")
events.insert(0, "event_id", [f"e{i:06d}" for i in range(1, len(events) + 1)])
# The mobile SDK sometimes delivers the same event twice: same event_id, later ingestion.
dup = events.sample(frac=0.03, random_state=1).copy()
dup["ingested_at"] = dup["ingested_at"] + pd.Timedelta(seconds=30)
events = pd.concat([events, dup]).sort_values(["event_time", "event_id"]).reset_index(drop=True)

req = []
for r in range(1, 601):
    user = f"u{rng.integers(1, 121):03d}"
    as_of = START + pd.Timedelta(days=3) + pd.Timedelta(seconds=int(rng.integers(0, 11 * 86400)))
    req.append((f"r{r:04d}", user, items.item_id.iloc[rng.integers(0, 200)], as_of,
                rng.choice(["5.0", "5.1"], p=[0.85, 0.15]), rng.choice(["ru-1", "eu-1"], p=[0.9, 0.1])))
requests = pd.DataFrame(req, columns=["request_id", "user_id", "item_id", "as_of", "app_version", "node"])


def to_iso(ts):
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def online_features(r, ev):
    """The production service. It mostly follows the contract, but has three bugs."""
    as_of = r.as_of
    item = items.set_index("item_id").loc[r.item_id]
    user_ev = ev[(ev.user_id == r.user_id) & (ev.event_time < as_of) & (ev.ingested_at <= as_of)]
    window = user_ev[user_ev.event_time >= as_of - pd.Timedelta(hours=24)]
    # Bug 1: no deduplication by event_id on node eu-1.
    if r.node != "eu-1":
        window = window.drop_duplicates("event_id")
        user_ev = user_ev.drop_duplicates("event_id")
    views = int(len(window))
    views_cat = int((window.category == item.category).sum())
    last = user_ev.event_time.max() if len(user_ev) else None
    minutes = None if last is None else (as_of - last).total_seconds() / 60
    hour = (as_of + pd.Timedelta(hours=3)).hour  # Europe/Moscow is UTC+3 all year
    angle = 2 * math.pi * hour / 24
    feats = {
        "views_24h": views,
        "views_cat_24h": views_cat,
        "minutes_since_last_view": None if minutes is None else minutes + float(rng.normal(0, 1e-9)),
        # Bug 2: app 5.1 sends price in kopecks and the service does not convert it.
        "price_rub": float(item.price_rub) * (100 if r.app_version == "5.1" else 1),
        # Bug 3: the service maps unknown categories to OTHER only on node ru-1.
        "category": item.category if item.category in CATEGORIES or r.node == "eu-1" else "OTHER",
        "hour_sin": math.sin(angle),
        "hour_cos": math.cos(angle),
    }
    keys = list(feats)
    rng.shuffle(keys)  # JSON field order is not part of the contract
    return {k: feats[k] for k in keys}


with open(OUT / "online_log.jsonl", "w") as f:
    for r in requests.itertuples():
        f.write(json.dumps({"request_id": r.request_id, "features": online_features(r, events)}, ensure_ascii=False) + "\n")

events.assign(event_time=events.event_time.map(to_iso), ingested_at=events.ingested_at.map(to_iso)).to_csv(OUT / "events.csv", index=False)
items.to_csv(OUT / "items.csv", index=False)
requests.assign(as_of=requests.as_of.map(to_iso)).to_csv(OUT / "requests.csv", index=False)
(OUT / "vocab.json").write_text(json.dumps({"category": CATEGORIES}, ensure_ascii=False) + "\n")
print(len(events), "events,", len(requests), "requests")
