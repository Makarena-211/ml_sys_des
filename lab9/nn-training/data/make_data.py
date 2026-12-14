"""Generate committed, chronological marketplace orders; no external data."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026


def make_data(destination=None):
    destination = Path(destination or Path(__file__).parent)
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    product_effect = rng.normal(0, 0.35, 900)
    seller_effect = rng.normal(0, 0.25, 140)
    result = {}
    offset = 0
    for name, n, start, products, sellers in [
        ("train", 6000, "2026-01-01", 800, 120),
        ("valid", 2000, "2026-04-02", 850, 130),
        ("test", 2000, "2026-07-02", 900, 140),
    ]:
        product = rng.integers(0, products, n)
        seller = rng.integers(0, sellers, n)
        price = np.round(rng.lognormal(np.log(4500), 0.55, n), 2)
        discount = np.round(rng.uniform(0, 0.5, n), 4)
        orders = rng.poisson(8, n)
        size_risk = np.round(rng.beta(2, 3, n), 4)
        delivery = rng.integers(1, 9, n)
        logits = (-3.5 + 3 * size_risk + 1.3 * (delivery > 5)
                  + 0.9 * (discount > 0.3) + 0.35 * (price > 7000)
                  - 0.03 * orders + product_effect[product] + seller_effect[seller])
        returned = rng.binomial(1, 1 / (1 + np.exp(-logits)))
        frame = pd.DataFrame({
            "order_id": [f"o{i:05d}" for i in range(offset, offset + n)],
            "delivered_at": pd.date_range(start, periods=n, freq=pd.Timedelta(days=30) / n),
            "product_id": [f"p{i}" for i in product],
            "seller_id": [f"s{i}" for i in seller],
            "price_rub": price, "discount": discount, "customer_orders": orders,
            "size_risk": size_risk, "delivery_days": delivery, "returned": returned,
        })
        frame.to_csv(destination / f"{name}.csv", index=False)
        result[name] = frame
        offset += n
    return result


if __name__ == "__main__":
    for name, frame in make_data().items():
        print(name, len(frame), int(frame.returned.sum()), frame.returned.mean())
