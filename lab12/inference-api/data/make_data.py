"""Детерминированные синтетические заказы; никаких внешних данных."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

SEED = 2026
DATA = Path(__file__).resolve().parent


def make_frames(seed=SEED):
    """Вернуть train (4000, 20 нарушений) и parity (200, 1 нарушение)."""
    rng = np.random.default_rng(seed)
    parts = []
    for n, offset in [(4000, 0), (200, 4000)]:
        amount = np.round(np.clip(rng.lognormal(8.5, 0.9, n), 100, 100000), 2)
        age = rng.integers(0, 731, n)
        prior = rng.poisson(8, n)
        recent = rng.poisson(1.2, n)
        logits = 0.6 * np.log1p(amount / 6000) - age / 300 + 0.8 * recent - 0.1 * prior
        weights = np.exp(logits - logits.max())
        fraud = np.zeros(n, dtype=int)
        fraud[rng.choice(n, n // 200, replace=False, p=weights / weights.sum())] = 1
        parts.append(pd.DataFrame({
            "store_key": [f"k{i:06d}" for i in range(offset, offset + n)],
            "amount_rub": amount, "account_age_days": age, "prior_orders": prior,
            "recent_orders_1h": recent, "fraud": fraud,
        }))
    return tuple(parts)


def write_data(output=DATA):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train, parity = make_frames()
    train.to_csv(output / "train.csv", index=False)
    parity.to_csv(output / "parity.csv", index=False)
    values = dict(zip(parity.store_key, map(int, parity.recent_orders_1h)))
    (output / "online_features.json").write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DATA)
    write_data(parser.parse_args().output)
