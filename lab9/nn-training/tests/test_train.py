from dataclasses import replace
import importlib.util
from pathlib import Path
import random

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, log_loss
import torch
from torch import nn


def max_difference(left, right):
    assert left.keys() == right.keys()
    return max((left[key] - right[key]).abs().max().item() for key in left)


def test_generator_is_reproducible_and_labels_mature(data, tmp_path):
    path = Path(__file__).resolve().parents[1] / "data/make_data.py"
    spec = importlib.util.spec_from_file_location("make_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated = module.make_data(tmp_path)
    assert [len(generated[name]) for name in ("train", "valid", "test")] == [6000, 2000, 2000]
    for name in generated:
        actual = pd.read_csv(tmp_path / f"{name}.csv")
        pd.testing.assert_frame_equal(actual, data[name])
        assert set(actual.returned) == {0, 1}
        assert actual.order_id.is_unique
    for left, right in [("train", "valid"), ("valid", "test")]:
        assert (pd.to_datetime(data[left].delivered_at).max() + pd.Timedelta(days=60)
                < pd.to_datetime(data[right].delivered_at).min())
    assert (pd.to_datetime(data["test"].delivered_at).max() + pd.Timedelta(days=60)
            < pd.Timestamp("2026-10-01"))
    assert len(set(pd.concat(data.values()).order_id)) == 10000


def test_encoder_fits_train_only_and_reserves_zero(training, small_data):
    train = small_data["train"]
    other = small_data["valid"].copy()
    other[training.CATEGORICAL] = "never-seen"
    other[training.NUMERIC] = 1e9
    x, z, state = training.encode(train, other)
    assert z["cat"].eq(0).all()
    assert x["cat"].dtype == torch.int64 and x["num"].dtype == torch.float32
    assert x["cat"].shape == (len(train), 2)
    np.testing.assert_allclose(state["mean"], train[training.NUMERIC].mean())
    np.testing.assert_allclose(state["scale"], train[training.NUMERIC].std(ddof=0))
    np.testing.assert_allclose(x["num"].mean(dim=0), 0, atol=1e-6)
    np.testing.assert_allclose(x["num"].std(dim=0, unbiased=False), 1, atol=1e-6)
    assert z["num"].min() > 1e4
    for i, col in enumerate(training.CATEGORICAL):
        assert set(state["maps"][col]) == set(train[col])
        assert state["cardinalities"][i] == train[col].nunique() + 1
    changed = train.assign(returned=1 - train.returned)
    x2, _, state2 = training.encode(changed, other)
    assert state["maps"] == state2["maps"]
    assert torch.equal(x["cat"], x2["cat"]) and torch.equal(x["num"], x2["num"])


def test_constant_numeric_feature_has_unit_scale(training, small_data):
    train = small_data["train"].copy()
    train["discount"] = 0.25
    x, _, state = training.encode(train, small_data["valid"])
    assert state["scale"][training.NUMERIC.index("discount")] == 1
    assert x["num"][:, training.NUMERIC.index("discount")].eq(0).all()
    assert x["num"].isfinite().all()


@pytest.mark.parametrize("step,expected", [(0, 0), (10, 0.004), (55, 0.002), (100, 0)])
def test_schedule_manual_values(training, step, expected):
    assert training.lr_at(step, 100, 10, 0.004) == pytest.approx(expected, abs=1e-12)


def test_schedule_without_warmup_and_invalid_inputs(training):
    assert training.lr_at(0, 100, 0, 0.004) == pytest.approx(0.004)
    for args in [(0, 0, 0, .01), (0, 10, 10, .01), (-1, 10, 2, .01)]:
        with pytest.raises(ValueError):
            training.lr_at(*args)


def test_model_outputs_logits_and_learns_embeddings(training, small_data):
    training.seed_everything(2026)
    batch, _, state = training.encode(small_data["train"], small_data["valid"])
    model = training.build_model(state["cardinalities"], 5, 8)
    embeddings = [module for module in model.modules() if isinstance(module, nn.Embedding)]
    assert len(embeddings) == 2
    assert [embedding.num_embeddings for embedding in embeddings] == state["cardinalities"]
    assert all(embedding.padding_idx == 0 and embedding.embedding_dim == 8 for embedding in embeddings)
    assert all(embedding.weight[0].eq(0).all() for embedding in embeddings)
    training.initialize_bias(model, batch["y"])
    assert model(batch["cat"], batch["num"]).shape == batch["y"].shape
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    before = [embedding.weight.detach().clone() for embedding in embeddings]
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        nn.functional.binary_cross_entropy_with_logits(
            model(batch["cat"], batch["num"]), batch["y"]).backward()
        optimizer.step()
    assert all(not torch.equal(old, embedding.weight) for old, embedding in zip(before, embeddings))
    assert all(embedding.weight[0].eq(0).all() for embedding in embeddings)


def test_initial_loss_equals_train_entropy(training, small_data):
    training.seed_everything(2026)
    batch, _, state = training.encode(small_data["train"], small_data["valid"])
    model = training.build_model(state["cardinalities"], 5, 8)
    training.initialize_bias(model, batch["y"])
    p = batch["y"].mean().item()
    entropy = -p * np.log(p) - (1 - p) * np.log(1 - p)
    assert training.validation_loss(model, batch) == pytest.approx(entropy, abs=1e-6)
    with torch.no_grad():
        probability = model(batch["cat"], batch["num"]).sigmoid()
    assert torch.allclose(probability, torch.full_like(probability, p), atol=1e-6)


def test_memorize_64_orders(training, small_data):
    training.seed_everything(2026)
    batch, _, state = training.encode(small_data["train"], small_data["valid"])
    batch = {key: value[:64] for key, value in batch.items()}
    model = training.build_model(state["cardinalities"], 5, 8)
    training.initialize_bias(model, batch["y"])
    before = training.validation_loss(model, batch)
    after = training.overfit_batch(model, batch)
    assert after < 0.03 and after < before / 10
    assert after == pytest.approx(training.validation_loss(model, batch), abs=1e-6)


def test_same_seed_same_weights(training, small_data):
    config = training.Config(epochs=4, batch_size=128, warmup=2, patience=100)
    first = training.train(config, small_data)
    second = training.train(config, small_data)
    assert max_difference(first["last_state"], second["last_state"]) == 0
    assert max_difference(first["model"].state_dict(), second["model"].state_dict()) == 0
    different = training.train(replace(config, seed=2027), small_data)
    assert max_difference(first["last_state"], different["last_state"]) > 1e-4
    assert first["step"] == 20


def test_resume_mid_epoch_and_optimizer_negative_control(training, small_data, tmp_path):
    # 5 batches/epoch; step 37 is INSIDE epoch 8. Horizon remains 100 steps.
    config = training.Config(epochs=20, batch_size=128, warmup=4, patience=100, stop_after=74)
    uninterrupted = training.train(config, small_data)
    expected_rng = (random.random(), np.random.random(), torch.rand(3))
    half = training.train(replace(config, stop_after=37), small_data, tmp_path)
    assert half["step"] == 37
    path = tmp_path / "latest.pt"
    saved = torch.load(path, weights_only=False)
    required = {"model", "optimizer", "step", "torch_rng", "numpy_rng", "python_rng",
                "permutation", "cursor", "best_state", "history", "encoder", "signature"}
    assert required <= saved.keys()
    assert saved["optimizer"]["state"] and saved["cursor"] == 256
    random.random(), np.random.random(), torch.rand(10)
    resumed = training.train(config, small_data, tmp_path, resume=True)
    actual_rng = (random.random(), np.random.random(), torch.rand(3))
    assert max_difference(uninterrupted["last_state"], resumed["last_state"]) <= 1e-7
    assert max_difference(uninterrupted["model"].state_dict(), resumed["model"].state_dict()) <= 1e-7
    assert uninterrupted["history"] == resumed["history"]
    assert actual_rng[:2] == expected_rng[:2] and torch.equal(actual_rng[2], expected_rng[2])
    # Broken control: retain weights and RNG but reset Adam moments.
    saved["optimizer"]["state"] = {}
    torch.save(saved, path)
    broken = training.train(config, small_data, tmp_path, resume=True)
    assert max_difference(uninterrupted["last_state"], broken["last_state"]) > 1e-5


def test_resume_rejects_changed_horizon_or_data(training, small_data, tmp_path):
    config = training.Config(epochs=4, batch_size=128, warmup=2, stop_after=7)
    training.train(config, small_data, tmp_path)
    with pytest.raises(ValueError, match="Config or data"):
        training.train(replace(config, epochs=5), small_data, tmp_path, resume=True)
    changed = {key: frame.copy() for key, frame in small_data.items()}
    changed["train"].loc[0, "price_rub"] += 100
    with pytest.raises(ValueError, match="Config or data"):
        training.train(config, changed, tmp_path, resume=True)


def test_early_stopping_restores_best_and_preserves_continuation(training, small_data, tmp_path, monkeypatch):
    config = training.Config(epochs=10, batch_size=128, warmup=2, patience=2)
    values = iter([0.5, 0.4, 0.6, 0.7])
    monkeypatch.setattr(training, "validation_loss", lambda model, batch: next(values))
    stopped = training.train(config, small_data, tmp_path)
    checkpoint = torch.load(tmp_path / "latest.pt", weights_only=False)
    assert stopped["stopped"] and stopped["step"] == 20
    assert stopped["best_epoch"] == 2 and stopped["best_loss"] == pytest.approx(0.4)
    assert max_difference(stopped["model"].state_dict(), checkpoint["best_state"]) == 0
    assert max_difference(stopped["last_state"], checkpoint["model"]) == 0
    assert max_difference(stopped["model"].state_dict(), stopped["last_state"]) > 1e-5
    values = iter([0.5, 0.4])
    monkeypatch.setattr(training, "validation_loss", lambda model, batch: next(values))
    best = training.train(replace(config, stop_after=10), small_data)
    assert max_difference(stopped["model"].state_dict(), best["last_state"]) == 0


def test_test_split_cannot_affect_training(training, small_data):
    config = training.Config(epochs=4, batch_size=128, warmup=2)
    first = training.train(config, small_data)
    second = training.train(config, {key: small_data[key] for key in ("train", "valid")})
    assert max_difference(first["last_state"], second["last_state"]) == 0


def test_comparison_metrics_and_no_test_in_fit(training, data, monkeypatch):
    original_train = training.train
    original_fit = training.lgb.LGBMClassifier.fit
    seen = []

    def audited_train(config, splits, *args, **kwargs):
        seen.append("mlp")
        assert splits["train"] is data["train"] and splits["valid"] is data["valid"]
        return original_train(config, splits, *args, **kwargs)

    def audited_fit(model, x, y, **kwargs):
        seen.append("gbdt")
        assert len(x) == len(data["train"])
        np.testing.assert_array_equal(y, data["train"].returned)
        np.testing.assert_array_equal(kwargs["eval_y"], data["valid"].returned)
        assert kwargs["categorical_feature"] == training.CATEGORICAL
        return original_fit(model, x, y, **kwargs)

    monkeypatch.setattr(training, "train", audited_train)
    monkeypatch.setattr(training.lgb.LGBMClassifier, "fit", audited_fit)
    first = training.compare_with_gbdt(data).set_index("model")
    assert set(first.index) == {"MLP", "LightGBM"}
    assert first.train_seconds.between(0, 120).all()
    assert first.pr_auc.between(0, 1).all() and first.log_loss.between(0, 2).all()
    changed = dict(data)
    changed["test"] = data["test"].assign(returned=1 - data["test"].returned)
    second = training.compare_with_gbdt(changed).set_index("model")
    assert seen == ["mlp", "gbdt", "mlp", "gbdt"]
    assert (abs(first.log_loss - second.log_loss) > 0.1).all()
    assert (abs(first.pr_auc - second.pr_auc) > 0.05).all()
    fitted = original_train(training.Config(), data)
    _, test, _ = training.encode(data["train"], data["test"])
    with torch.no_grad():
        probability = fitted["model"](test["cat"], test["num"]).sigmoid().numpy()
    assert first.loc["MLP", "pr_auc"] == pytest.approx(average_precision_score(test["y"], probability))
    assert first.loc["MLP", "log_loss"] == pytest.approx(log_loss(test["y"], probability))
