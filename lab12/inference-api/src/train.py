"""Обучение небольшой модели и сохранение переносимого артефакта."""
import json
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.contracts import FEATURE_NAMES, ROOT
from src.features import prepare_features


def train_artifact(output, data_dir=ROOT / "data"):
    """Прочитать train.csv, обучить LogisticRegression и вернуть sklearn-модель.

    C=1, max_iter=300, random_state=2026; X = prepare_features(train), y = fraud.
    Сохранить model.json: coef (4 float), intercept (float).
    manifest.json: model_version='antifraud-2026.1', threshold=0.02,
    feature_names=list(FEATURE_NAMES), seed=2026. Создать каталог output.
    Онлайн-хранилище здесь не вызывается: recent_orders_1h уже дан в CSV.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(Path(data_dir) / "train.csv")
    model = LogisticRegression(C=1, max_iter=300, random_state=2026)
    model.fit(prepare_features(frame), frame["fraud"].to_numpy())
    (output / "model.json").write_text(json.dumps({
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "model_version": "antifraud-2026.1",
        "threshold": 0.02,
        "feature_names": list(FEATURE_NAMES),
        "seed": 2026,
    }), encoding="utf-8")
    return model


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    train_artifact(parser.parse_args().output)
