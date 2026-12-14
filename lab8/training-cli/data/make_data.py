"""Детерминированные независимые отзывы; запускай из корня лабораторной."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


LABELS = ("маломерит", "большемерит", "нет")
PHRASES = (
    ("тесно пальцам", "стопа сжата", "нужен размер побольше", "слишком узко"),
    ("пятка болтается", "нужен размер поменьше", "слишком свободно", "длинная стелька"),
    ("размер подошел", "сидят удобно", "по размерной сетке", "посадка в самый раз"),
)


def make_data(path, seed=2026, n=1800):
    """Записывает CSV в UTF-8 с LF. Случайность локальна, seed обучения независим."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed: нужен int от 0 до 2**32 - 1")
    if type(n) is not int or n < 120 or n % 3:
        raise ValueError("n: нужно целое число от 120, кратное 3")
    rng = np.random.default_rng(seed)
    latent = np.repeat(np.arange(3), n // 3)
    rng.shuffle(latent)
    rows = []
    for i, category in enumerate(latent):
        phrase = rng.choice(PHRASES[category])
        product = rng.choice(("кроссовки", "ботинки", "кеды"))
        detail = rng.choice(("цвет зеленый", "пришли быстро", "упаковка целая"))
        # Независимый шум аннотации: при замене возможна и прежняя метка.
        label = int(rng.integers(3)) if rng.random() < 0.18 else int(category)
        rows.append((f"r{i:05d}", f"{product} {phrase} {detail}", LABELS[label]))
    frame = pd.DataFrame(rows, columns=["review_id", "text", "label"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/reviews.csv")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n", type=int, default=1800)
    args = parser.parse_args()
    frame = make_data(args.output, args.seed, args.n)
    print(f"rows={len(frame)}")
    print(frame["label"].value_counts().sort_index().to_json(force_ascii=False))


if __name__ == "__main__":
    main()
