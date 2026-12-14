import importlib.util
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from conftest import LAB


class PredictSpy(ClassifierMixin, BaseEstimator):
    """Наблюдает за порядком fit/predict и выдаёт постоянный score."""
    events = []

    def fit(self, X, y):
        type(self).events.append(("fit", len(X)))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        type(self).events.append(("predict", len(X)))
        return np.tile([0.98, 0.02], (len(X), 1))


def test_data_generator_is_deterministic_and_splits_have_label_gap():
    spec = importlib.util.spec_from_file_location("make_data", LAB / "data" / "make_data.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    a, b = generator.generate(), generator.generate()
    assert [len(a[name]) for name in ("train", "valid", "test")] == [18000, 6000, 6000]
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])
        assert a[name].to_csv(index=False, lineterminator="\n") == (LAB / "data" / f"{name}.csv").read_text()
        assert 0.015 < a[name].fraud.mean() < 0.03
        assert (a[name].account_group == np.where(a[name].account_age_days < 30, "new", "old")).all()
    ids = [set(a[name].order_id) for name in ("train", "valid", "test")]
    assert not (ids[0] & ids[1] or ids[1] & ids[2] or ids[0] & ids[2])
    for left, right in (("train", "valid"), ("valid", "test")):
        assert a[left].order_time.max() + pd.Timedelta(days=7) < a[right].order_time.min()
    assert not generator.generate(seed=2027)["train"].equals(a["train"])


def test_candidates_are_independent_and_use_required_models(ladder):
    candidates = ladder.make_candidates()
    assert [(c.name, c.complexity) for c in candidates] == [
        ("constant", 0), ("rule", 1), ("logistic", 2), ("hgb", 3), ("hgb_weighted", 4)]
    models = {c.name: c.model for c in candidates}
    assert isinstance(models["constant"], DummyClassifier)
    assert models["constant"].strategy == "prior"
    assert isinstance(models["logistic"], Pipeline)
    assert isinstance(models["logistic"].named_steps["clf"], LogisticRegression)
    prep = models["logistic"].named_steps["prep"]
    assert isinstance(dict((t[0], t[1]) for t in prep.transformers)["num"], StandardScaler)
    enc = dict((t[0], t[1]) for t in prep.transformers)["cat"]
    assert isinstance(enc, OneHotEncoder) and enc.handle_unknown == "ignore"
    for name, weight in (("hgb", None), ("hgb_weighted", "balanced")):
        assert isinstance(models[name].named_steps["clf"], HistGradientBoostingClassifier)
        assert models[name].named_steps["clf"].class_weight == weight
    assert len({id(models[name].named_steps["prep"]) for name in ("logistic", "hgb", "hgb_weighted")}) == 3


def test_preprocessing_fits_only_train_with_validation_substitution(ladder, data):
    train, valid = data["train"], data["valid"]
    before = train.copy(deep=True)
    poisoned = valid.copy(deep=True)
    poisoned[ladder.NUMERIC] = 100_000_000.0
    poisoned["payment_method"] = "future_only"
    candidate = next(c for c in ladder.make_candidates() if c.name == "logistic")
    normal = ladder.evaluate(candidate, train, valid)["model"]
    changed = ladder.evaluate(candidate, train, poisoned)["model"]
    for fitted in (normal, changed):
        prep = fitted.named_steps["prep"]
        scaler = prep.named_transformers_["num"]
        np.testing.assert_allclose(scaler.mean_, train[ladder.NUMERIC].mean())
        np.testing.assert_allclose(scaler.var_, train[ladder.NUMERIC].var(ddof=0))
        assert scaler.n_samples_seen_ == len(train)
        assert set(prep.named_transformers_["cat"].categories_[0]) == set(train.payment_method)
        assert list(fitted.feature_names_in_) == ladder.FEATURES
    np.testing.assert_allclose(normal.named_steps["clf"].coef_, changed.named_steps["clf"].coef_)
    assert not hasattr(candidate.model.named_steps["clf"], "classes_")
    pd.testing.assert_frame_equal(train, before)


def test_constant_ap_is_prevalence_and_boosting_improves(results, data):
    assert results["constant"]["pr_auc"] == pytest.approx(data["valid"].fraud.mean())
    assert results["hgb"]["pr_auc"] > results["constant"]["pr_auc"] + 0.2
    assert results["hgb"]["recall_at_capacity"] > results["constant"]["recall_at_capacity"] + 0.2
    for row in results.values():
        assert 0 <= row["pr_auc"] <= 1 and 0 <= row["recall_at_capacity"] <= 1
        assert np.isfinite(row["latency_ms"]) and row["latency_ms"] > 0
        assert row["model_bytes"] == len(pickle.dumps(row["model"], protocol=5))


def test_timing_excludes_warmup_and_measures_five_full_batches(ladder, data, monkeypatch):
    events = PredictSpy.events = []
    ticks = iter([0, 0.004, 1, 1.001, 2, 2.005, 3, 3.002, 4, 4.003])

    def fake_clock():
        events.append(("clock", None))
        return next(ticks)

    monkeypatch.setattr(ladder, "perf_counter", fake_clock)
    result = ladder.evaluate(ladder.Candidate("spy", 0, PredictSpy()), data["train"], data["valid"])
    assert events[:3] == [("fit", 18000), ("predict", 6000), ("predict", 1000)]
    assert events[3:] == [("clock", None), ("predict", 1000), ("clock", None)] * 5
    assert result["latency_ms"] == pytest.approx(3.0)


def test_small_validation_batch_and_empty_input(ladder, data):
    PredictSpy.events = []
    ladder.evaluate(ladder.Candidate("spy", 0, PredictSpy()), data["train"], data["valid"].iloc[:70])
    assert PredictSpy.events == [("fit", 18000), ("predict", 70)] + [("predict", 1000)] * 6
    for train, valid in ((data["train"].iloc[:0], data["valid"]),
                         (data["train"], data["valid"].iloc[:0])):
        with pytest.raises(ValueError, match="непуст"):
            ladder.evaluate(ladder.Candidate("spy", 0, PredictSpy()), train, valid)


def test_top_capacity_has_fixed_budget_and_tie_break_without_labels(ladder):
    ids = np.array([f"o{i:03d}" for i in range(200)])
    y = np.zeros(200, dtype=int)
    y[[0, 1, 2, 3]] = 1
    assert ladder.recall_at_capacity(y, np.ones(200), ids) == 0.75
    order = np.arange(199, -1, -1)
    assert ladder.recall_at_capacity(y[order], np.ones(200), ids[order]) == 0.75
    assert ladder.recall_at_capacity([1] * 60, np.ones(60), ids[:60]) == 0.0
    assert np.isnan(ladder.recall_at_capacity([0] * 200, np.ones(200), ids))


def test_rule_uses_both_conditions(ladder, data):
    rule = next(c.model for c in ladder.make_candidates() if c.name == "rule")
    X = data["train"].iloc[:4].copy()
    X["orders_1h"], X["distance_km"] = [2, 3, 3, 4], [450, 449, 450, 700]
    rule.fit(data["train"][ladder.FEATURES], data["train"].fraud)
    np.testing.assert_array_equal(rule.predict_proba(X)[:, 1], [0, 0, 1, 1])


def manual_results():
    return [dict(name="constant", complexity=0, pr_auc=0.02, latency_ms=0.1),
            dict(name="rule", complexity=1, pr_auc=0.39, latency_ms=0.2),
            dict(name="logistic", complexity=2, pr_auc=0.41, latency_ms=2.0),
            dict(name="hgb", complexity=3, pr_auc=0.42, latency_ms=8.0),
            dict(name="hgb_weighted", complexity=4, pr_auc=0.415, latency_ms=9.0)]


def test_choose_respects_both_inclusive_boundaries_and_complexity(ladder):
    rows = manual_results()
    assert ladder.choose(rows, 2.0) == "logistic"
    assert ladder.choose(list(reversed(rows)), 10.0) == "logistic"
    rows[2]["pr_auc"] = 0.409
    assert ladder.choose(rows, 8.0) == "hgb"


def test_choose_does_not_silently_lower_quality_if_best_is_too_slow(ladder):
    rows = manual_results()
    with pytest.raises(ValueError, match="Нет модели"):
        ladder.choose(rows, 0.5)
    with pytest.raises(ValueError, match="Нет модели"):
        ladder.choose(rows, 0.01)
    with pytest.raises(ValueError, match="Нет результатов"):
        ladder.choose([], 20)


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf")])
def test_choose_rejects_invalid_budget(ladder, budget):
    with pytest.raises(ValueError, match="Бюджет"):
        ladder.choose(manual_results(), budget)


def test_slices_find_hidden_hard_intersection(results, data, ladder):
    before = data["valid"].copy(deep=True)
    table, worst = ladder.slice_report(results["hgb"]["model"], data["valid"])
    assert worst == "account_group=new & payment_method=cash_on_delivery"
    assert len(table) == 11
    hard = table.set_index("slice").loc[worst]
    assert hard["n"] >= 200 and hard["n_positive"] >= 5
    assert hard["pr_auc"] < 0.1 and hard["recall_at_capacity"] < 0.1
    assert (table["selected"] == np.floor(table["n"] * 0.015)).all()
    pd.testing.assert_frame_equal(data["valid"], before)


def test_slice_no_positives_and_no_eligible_intersections(ladder, data):
    valid = data["valid"].iloc[:200].copy()
    valid["fraud"] = 0
    PredictSpy.events = []
    table, worst = ladder.slice_report(PredictSpy(), valid)
    assert table[["pr_auc", "recall_at_capacity"]].isna().all().all()
    assert worst is None
    assert PredictSpy.events == [("predict", 200)]
