"""Детерминированные показы маркетплейса; файл данных для тестов не нужен."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

FEATURES = ("price_rub", "discount", "previous_orders", "size_risk", "delivery_days_estimate")


def make_data(n: int = 1001, seed: int = 2026) -> pd.DataFrame:
    """Одна строка — показ; bought означает покупку за следующие семь дней.

    Окна меток считаются закрытыми. purchase_probability — скрытая вероятность
    генератора, она и идентификаторы не входят в FEATURES. CSV необязателен.
    """
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "impression_id": np.arange(n),
        "user_id": [f"u{i % 137}" for i in range(n)],
        "product_id": [f"p{i % 83}" for i in range(n)],
        "price_rub": rng.integers(1000, 12001, n),
        "discount": rng.uniform(0, 0.4, n),
        "previous_orders": rng.poisson(4, n),
        "size_risk": rng.beta(2, 5, n),
        "delivery_days_estimate": rng.integers(1, 8, n),
    })
    frame.loc[0, ["user_id", "product_id", "price_rub", "discount"]] = ["u17", "p42", 6000, 0.25]
    logits = (-0.7 - frame.price_rub / 8000 + 3 * frame.discount
              + 0.5 * np.log1p(frame.previous_orders) - 1.5 * frame.size_risk
              - 0.15 * frame.delivery_days_estimate)
    frame["purchase_probability"] = 1 / (1 + np.exp(-logits))
    frame["bought"] = (rng.random(n) < frame.purchase_probability).astype("int64")
    return frame


def feature_array(frame: pd.DataFrame) -> np.ndarray:
    """Пять признаков с фиксированными масштабами, без обучения на метках."""
    return np.column_stack((
        frame.price_rub / 8000,
        frame.discount,
        np.log1p(frame.previous_orders) / 3,
        frame.size_risk,
        frame.delivery_days_estimate / 7,
    )).astype(np.float64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1001)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("impressions.csv"))
    args = parser.parse_args()
    frame = make_data(args.n, args.seed)
    frame.to_csv(args.output, index=False)
    print(f"rows={len(frame)} bought={int(frame.bought.sum())}")
