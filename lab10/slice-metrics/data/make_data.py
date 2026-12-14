"""Synthetic return probabilities, not fraud data. All orders are independent."""
from pathlib import Path

import numpy as np
import pandas as pd


def make_data(seed=2026):
    """Return a reproducible evaluation frame; no model fitting or seed search."""
    rng = np.random.default_rng(seed)
    n_core, n_noise, n_tiny = 6000, 1200, 60
    n = n_core + n_noise + n_tiny
    group = rng.choice(["new", "old"], n, p=[0.25, 0.75])
    payment = rng.choice(["card", "wallet", "cash_on_delivery"], n,
                         p=[0.5, 0.25, 0.25])
    region = rng.choice(["central", "north", "east"], n)
    category = np.full(n, "shoes", dtype=object)
    category[:n_core] = rng.choice(["shoes", "clothes", "home"], n_core)
    for i in range(12):
        category[n_core + i * 100:n_core + (i + 1) * 100] = f"noise_{i:02d}"
    for i in range(3):
        category[n_core + n_noise + i * 20:n_core + n_noise + (i + 1) * 20] = f"tiny_{i}"
    # All regions and categories are fixed before observing labels.
    latent = rng.random(n)
    latent = np.where(np.arange(n) < n_core,
                      0.02 + 0.66 * latent, 0.05 + 0.5 * latent)
    y = rng.binomial(1, latent)
    # The current model is close to the population rate: little resolution,
    # but good aggregate calibration on the main population.
    a = np.clip(0.35 + rng.normal(0, 0.01, n), 0.001, 0.999)
    b = np.clip(latent + 0.055 + rng.normal(0, 0.035, n), 0.001, 0.999)
    regression = (group == "new") & (payment == "cash_on_delivery")
    b[regression] = np.clip(latent[regression] + 0.38, 0.001, 0.999)
    # Null slices: equally distributed independent prediction noise in A and B.
    # They are finite-sample noise, not further population regressions.
    null = np.arange(n) >= n_core
    a[null] = np.clip(latent[null] + rng.normal(0, 0.12, null.sum()), 0.001, 0.999)
    b[null] = np.clip(latent[null] + rng.normal(0, 0.12, null.sum()), 0.001, 0.999)
    return pd.DataFrame({
        "order_id": [f"o{i:05d}" for i in range(n)],
        "delivered_at": pd.date_range("2026-06-01", periods=n, freq="5min"),
        "returned": y, "score_a": a, "score_b": b,
        "account_group": group, "region": region,
        "payment_method": payment, "category": category,
    })


if __name__ == "__main__":
    path = Path(__file__).with_name("orders.csv")
    frame = make_data()
    frame.to_csv(path, index=False, float_format="%.10f")
    print(f"{path.name}: {len(frame)} orders, {frame.returned.sum()} returns")
