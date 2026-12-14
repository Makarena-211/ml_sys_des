"""Independent synthetic delivered orders; no model or data downloads."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["price_rub", "discount", "size_risk", "customer_orders",
            "delivery_days", "seller_return_rate", "is_footwear", "new_buyer"]
FEATURES += [f"history_{i}" for i in range(8)]
SEED = 2026


def make_data(seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Return fresh train/valid/test frames, 4096/2048/2048 independent rows.

    One row is a delivered order. returned is return within 60 days; all
    windows are closed at snapshot 2026-10-01. Slice uses only input fields.
    history_* are nuisance aggregates available before delivery.
    """
    rng = np.random.default_rng(seed)
    parts = {}
    for split, n, start in [("train", 4096, "2026-01-01"),
                             ("valid", 2048, "2026-04-01"),
                             ("test", 2048, "2026-07-01")]:
        price = rng.uniform(1000, 12000, n)
        discount = rng.uniform(0, 0.5, n)
        size = rng.uniform(0, 1, n)
        orders = rng.poisson(5, n)
        delivery = rng.integers(1, 9, n)
        seller = rng.uniform(0.02, 0.3, n)
        footwear = rng.binomial(1, 0.5, n)
        new = rng.binomial(1, 0.25, n)
        history = rng.normal(size=(n, 8))
        logit = (-3.4 + 3.2 * size * footwear + 1.1 * discount
                 + 3 * seller + 0.09 * delivery + 0.45 * new
                 - 0.07 * orders + 0.000035 * price)
        y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
        frame = pd.DataFrame(np.column_stack([price, discount, size, orders,
                             delivery, seller, footwear, new, history]),
                             columns=FEATURES)
        frame.insert(0, "order_id", [f"{split}-{i:05d}" for i in range(n)])
        frame["delivered_at"] = pd.Timestamp(start, tz="UTC") + pd.to_timedelta(
            np.arange(n) % 28, unit="D")
        frame["returned"] = y.astype("int64")
        parts[split] = frame
    return parts


if __name__ == "__main__":
    for name, frame in make_data().items():
        mask = (frame.is_footwear == 1) & (frame.size_risk >= 0.65)
        print(f"{name}: n={len(frame)}, returns={frame.returned.sum()}, "
              f"slice_n={mask.sum()}, slice_returns={frame.loc[mask, 'returned'].sum()}")
