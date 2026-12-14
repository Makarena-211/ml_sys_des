"""Воспроизвести измерения, приведённые в отчёте."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import lightgbm
import numpy
import pandas
import sklearn
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))
import train as training


def max_difference(left, right):
    return max((left[key] - right[key]).abs().max().item() for key in left)


def main():
    data = training.load_data()
    training.seed_everything(2026)
    batch, _, state = training.encode(data["train"], data["valid"])
    sample = {name: value[:64] for name, value in batch.items()}
    model = training.build_model(state["cardinalities"], len(training.NUMERIC), 8)
    training.initialize_bias(model, sample["y"])
    initial_loss = training.validation_loss(model, sample)
    final_loss = training.overfit_batch(model, sample)

    unseen = data["valid"].iloc[:2].copy()
    unseen["product_id"] = "new-product"
    unseen["seller_id"] = "new-seller"
    _, unknown, _ = training.encode(data["train"], unseen)

    config = training.Config(epochs=20, batch_size=128, warmup=4,
                             patience=100, stop_after=74)
    uninterrupted = training.train(config, data)
    with TemporaryDirectory() as directory:
        training.train(replace(config, stop_after=37), data, directory)
        checkpoint = torch.load(Path(directory) / "latest.pt", weights_only=False)
        resumed = training.train(config, data, directory, resume=True)
        checkpoint["optimizer"]["state"] = {}
        torch.save(checkpoint, Path(directory) / "latest.pt")
        without_optimizer = training.train(config, data, directory, resume=True)

    comparison = training.compare_with_gbdt(data)
    comparison.to_csv(LAB / "reports" / "results.csv", index=False)
    summary = {
        "seed": 2026,
        "versions": {
            "torch": torch.__version__,
            "lightgbm": lightgbm.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "sklearn": sklearn.__version__,
        },
        "overfit_64": {"initial_loss": initial_loss, "final_loss": final_loss},
        "unknown_category_indices": unknown["cat"].tolist(),
        "resume": {
            "step": uninterrupted["step"],
            "max_last_weight_difference": max_difference(
                uninterrupted["last_state"], resumed["last_state"]),
            "max_best_weight_difference": max_difference(
                uninterrupted["model"].state_dict(), resumed["model"].state_dict()),
            "max_difference_without_optimizer": max_difference(
                uninterrupted["last_state"], without_optimizer["last_state"]),
            "history_equal": uninterrupted["history"] == resumed["history"],
        },
        "comparison": [
            {key: None if pandas.isna(value) else value
             for key, value in row.items()}
            for row in comparison.to_dict(orient="records")
        ],
    }
    (LAB / "reports" / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
