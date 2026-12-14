"""Детерминированные заказы; запуск: python data/make_data.py.

fraud — результат независимой учебной проверки через 7 дней. В трудном
пересечении сегментов исход зависит от скрытого сигнала, недоступного модели.
Это контролируемый пробел в признаках, а не изменение распределения между split.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
SPLITS = (("train", "2026-01-01", 30, 18_000),
          ("valid", "2026-02-08", 10, 6_000),
          ("test", "2026-02-26", 10, 6_000))


def make_split(rng, start, days, n, offset):
    age = np.where(rng.random(n) < 0.3, rng.integers(0, 30, n),
                   rng.integers(30, 1500, n))
    payment = rng.choice(["card", "wallet", "cash_on_delivery"], n,
                         p=[0.45, 0.2, 0.35])
    amount = np.round(rng.lognormal(np.log(6000), 0.7, n), 2)
    velocity = rng.poisson(1.1, n)
    distance = np.round(rng.exponential(400, n), 2)
    device = np.round(rng.random(n), 5)
    risk = (0.001 + 0.45 * ((velocity >= 3) & (distance >= 450))
            + 0.45 * ((device >= 0.95) & (amount >= 9000)))
    hard = (age < 30) & (payment == "cash_on_delivery")
    risk[hard] = 0.025
    fraud = (rng.random(n) < risk).astype(int)
    timestamps = pd.Timestamp(start, tz="UTC") + pd.to_timedelta(
        np.arange(n) * (days * 86400 // n), unit="s")
    return pd.DataFrame({
        "order_id": [f"o{i:06d}" for i in range(offset, offset + n)],
        "order_time": timestamps, "amount_rub": amount, "account_age_days": age,
        "orders_1h": velocity, "distance_km": distance, "device_risk": device,
        "payment_method": payment,
        "account_group": np.where(age < 30, "new", "old"), "fraud": fraud,
    })


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    result, offset = {}, 1
    for name, start, days, n in SPLITS:
        result[name] = make_split(rng, start, days, n, offset)
        offset += n
    return result


def main():
    for name, frame in generate().items():
        frame.to_csv(Path(__file__).resolve().parent / f"{name}.csv", index=False,
                     lineterminator="\n")
        print(f"{name}: n={len(frame)}, fraud={frame.fraud.sum()}, "
              f"rate={frame.fraud.mean():.6f}")


if __name__ == "__main__":
    main()
