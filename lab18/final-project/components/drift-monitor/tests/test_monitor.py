import copy

import numpy as np
import pandas as pd
import pytest


def test_broken_feature_alerts_immediately(reports):
    report = reports["broken"]
    alerts = report["alerts"].query("feature == 'activity_z'")
    assert alerts.to_dict("records") == [{"day": 10, "feature": "activity_z", "kind": "data_quality"}]
    daily = report["daily"].query("feature == 'activity_z' and day >= 10")
    assert daily.contract_failed.all() and daily.active.all()
    assert daily.p_value.isna().all()


def test_gradual_price_requires_three_days(reports):
    report = reports["price"]
    price = report["daily"].query("feature == 'price'").set_index("day")
    alerts = report["alerts"].query("feature == 'price'")
    assert not alerts.empty
    first = int(alerts.iloc[0].day)
    assert price.loc[first - 2:first, "candidate"].all()
    assert price.loc[first, "streak"] == 3
    assert not price.loc[:first - 1, "active"].any()
    assert report["alerts"].query("feature == 'score'").shape[0] == 1


def test_correlation_detected_only_by_domain(reports):
    report = reports["correlation"]
    assert report["alerts"].to_dict("records") == [{"day": 12, "feature": "domain", "kind": "drift"}]
    assert not report["daily"].query("feature != 'domain'").candidate.any()
    assert report["daily"].query("feature == 'domain' and day >= 10").statistic.min() > 0.85


def test_noise_no_alerts_and_correct_family(reports):
    report = reports["noise"]
    assert report["alerts"].empty
    for _, group in report["daily"].groupby("day"):
        assert len(group) == 6  # 4 KS, 1 chi2, 1 AUC (без p)
        rows = group[group.p_value.notna()]
        np.testing.assert_allclose(rows.p_adjusted, np.minimum(1, rows.p_value * len(rows)))
    assert not report["daily"].query("feature == 'domain'").p_adjusted.notna().any()


def _toy(impl, monkeypatch, days, signals, n=100):
    ref = pd.DataFrame({"a": np.linspace(-1, 1, 100), "b": np.linspace(-2, 2, 100)})
    batches = pd.concat([ref.iloc[:n].assign(day=day, a=float(signal))
                         for day, signal in zip(days, signals)], ignore_index=True)
    config = {"numeric": ["a", "b"], "categorical": [], "domain_columns": ["a", "b"],
              "bins": 10, "alpha": 0.01, "psi_threshold": 0.08, "tv_threshold": 0.1,
              "auc_threshold": 0.75, "consecutive_days": 3, "min_size": 30, "contracts": {}}
    monkeypatch.setattr(impl, "domain_classifier_auc", lambda a, b: 0.5)
    monkeypatch.setattr(impl, "ks_test", lambda a, b: {"statistic": 0.5, "p_value": 0.001 if np.all(np.asarray(b) > 0) else 1.0})
    monkeypatch.setattr(impl, "psi", lambda a, b, bins: 0.2)
    return ref, batches, config


def test_persistence_reset_and_rearm(impl, monkeypatch):
    ref, batch, config = _toy(impl, monkeypatch, range(1, 10), [1, 1, 0, 1, 1, 1, 1, 0, 1])
    report = impl.monitor(batch.sample(frac=1, random_state=42), ref, config)
    assert report["alerts"].query("feature == 'a'").day.tolist() == [6]
    # После сброса ещё одна полная серия должна открыть новый инцидент.
    extra = pd.concat([batch, batch.query("day == 9").assign(day=10),
                       batch.query("day == 9").assign(day=11)], ignore_index=True)
    assert impl.monitor(extra, ref, config)["alerts"].query("feature == 'a'").day.tolist() == [6, 11]


def test_missing_calendar_day_breaks_streak(impl, monkeypatch):
    ref, batch, config = _toy(impl, monkeypatch, [1, 2, 4, 5, 6], [1] * 5)
    assert impl.monitor(batch, ref, config)["alerts"].query("feature == 'a'").day.tolist() == [6]


def test_small_day_breaks_streak(impl, monkeypatch):
    ref, batch, config = _toy(impl, monkeypatch, [1, 2, 3, 4, 5, 6], [1] * 6)
    batch = batch.drop(batch.index[(batch.day == 3)][10:])
    report = impl.monitor(batch, ref, config)
    assert report["alerts"].query("feature == 'a'").day.tolist() == [6]
    assert report["daily"].query("day == 3").status.eq("insufficient_data").all()


def test_monitor_uses_adjusted_not_raw_p(impl, monkeypatch):
    ref, batch, config = _toy(impl, monkeypatch, [1], [1])
    config["consecutive_days"] = 1
    monkeypatch.setattr(impl, "ks_test", lambda a, b: {"statistic": 0.5, "p_value": 0.007})
    report = impl.monitor(batch, ref, config)
    assert report["alerts"].empty  # raw 0.007 < 0.01; adjusted 0.014 > 0.01


def test_statistical_significance_needs_effect_size(impl, monkeypatch):
    ref, batch, config = _toy(impl, monkeypatch, [1, 2, 3], [1, 1, 1])
    monkeypatch.setattr(impl, "psi", lambda a, b, bins: 0.001)
    assert impl.monitor(batch, ref, config)["alerts"].empty


def test_missing_feature_is_immediate_even_small_batch(impl, monkeypatch):
    ref, batch, config = _toy(impl, monkeypatch, [1], [1], n=10)
    batch.loc[0, "a"] = np.nan
    report = impl.monitor(batch, ref, config)
    assert report["alerts"].to_dict("records") == [{"day": 1, "feature": "a", "kind": "data_quality"}]


def test_empty_stream_and_invalid_day(impl, data, config):
    empty = data["batches"].iloc[:0].copy()
    assert impl.monitor(empty, data["reference"], config)["alerts"].empty
    bad = data["batches"].iloc[:100].copy()
    bad["day"] = 1.5
    with pytest.raises(ValueError):
        impl.monitor(bad, data["reference"], config)


def test_other_seed_detects_mechanisms_without_hardcoding(impl, generator, config):
    data = generator.make_data(seed=2027, n=400, days=12)
    for scenario in ("broken", "correlation"):
        batch = data["batches"].query("scenario == @scenario and day >= 10")
        report = impl.monitor(batch, data["reference"], config)
        events = report["alerts"]
        assert (events.feature == ("activity_z" if scenario == "broken" else "domain")).any()


def test_input_frames_are_not_mutated(impl, monkeypatch):
    ref, batch, config = _toy(impl, monkeypatch, [1, 2, 3], [1] * 3)
    before = copy.deepcopy((ref, batch, config))
    impl.monitor(batch, ref, config)
    pd.testing.assert_frame_equal(ref, before[0])
    pd.testing.assert_frame_equal(batch, before[1])
    assert config == before[2]
