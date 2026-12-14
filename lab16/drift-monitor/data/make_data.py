"""Детерминированные независимые потоки заказов; никаких подборов seed по тестам."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

SCENARIOS = ("noise", "broken", "price", "correlation")


def make_data(seed=2026, n=600, days=20):
    """Вернуть reference, batches, predictions, labels как DataFrame.

    В каждой партии n независимых заказов. Один фиксированный эталон из 2*n
    строк; сценарии имеют отдельные RNG-потоки. Номер дня начинается с 1.
    Цена растёт с дня 7 на exp(0.06*(day-6)); с дня 10 activity_z обнулён
    в broken, корреляция меняется с +0.9 на -0.9 в correlation.
    Метки антифрода: учебное окно 45 дней; каждый пятый день доставка
    меток задержана ещё на 2 дня. Снимок as_of находится в начале дня 60.
    """
    if n < 30 or days < 1:
        raise ValueError("n >= 30, days >= 1 required")
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]

    def sample(rng, size, rho=0.9):
        z = rng.normal(size=(size, 2))
        activity = z[:, 0]
        basket = rho * activity + np.sqrt(1 - rho**2) * z[:, 1]
        price = rng.lognormal(np.log(6000), 0.45, size)
        score = expit(-5.5 + 0.35 * activity + 0.25 * np.log(price / 6000))
        return pd.DataFrame({"price": price, "activity_z": activity,
                             "basket_z": basket, "score": score,
                             "payment": rng.choice(["card", "wallet"], size, p=[0.7, 0.3])})

    reference = sample(streams[0], 2 * n)
    parts = []
    for scenario, rng in zip(SCENARIOS, streams[1:5]):
        for day in range(1, days + 1):
            rho = -0.9 if scenario == "correlation" and day >= 10 else 0.9
            batch = sample(rng, n, rho)
            if scenario == "broken" and day >= 10:
                batch["activity_z"] = 0.0
            if scenario == "price":
                batch["price"] *= np.exp(0.06 * max(day - 6, 0))
            # Замороженная модель действительно потребляет текущие входы.
            batch["score"] = expit(-5.5 + 0.35 * batch.activity_z
                                    + 0.25 * np.log(batch.price / 6000))
            batch.insert(0, "day", day)
            batch.insert(0, "scenario", scenario)
            parts.append(batch)
    batches = pd.concat(parts, ignore_index=True)

    # Качество оценивается на отдельном журнале спокойного потока.
    predictions = batches[batches.scenario == "noise"][["day", "score"]].reset_index(drop=True)
    predictions.insert(0, "order_id", [f"o{i:05d}" for i in range(len(predictions))])
    predictions["predicted_at"] = (pd.Timestamp("2026-06-01", tz="UTC")
                                    + pd.to_timedelta(predictions.day - 1, unit="D"))
    predictions["as_of"] = pd.Timestamp("2026-07-30", tz="UTC")
    labels = predictions[["order_id"]].copy()
    labels["y"] = streams[5].binomial(1, predictions.score)
    labels["available_at"] = (predictions.predicted_at + pd.Timedelta(days=45)
                              + pd.to_timedelta(np.where(predictions.day % 5 == 0, 2, 0), unit="D"))
    predictions = predictions.drop(columns="day")
    return {"reference": reference, "batches": batches,
            "predictions": predictions, "labels": labels}


def main():
    data = make_data()
    for name, frame in data.items():
        frame.to_csv(Path(__file__).parent / f"{name}.csv", index=False, float_format="%.12g")
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
