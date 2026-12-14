import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss

BAD = "account_group=new & payment_method=cash_on_delivery"
LAB = Path(__file__).resolve().parents[1]


def test_data_contract(frame, generator):
    expected = generator.make_data()
    assert len(frame) == 7260 and frame.order_id.is_unique
    assert not frame.isna().any().any()
    np.testing.assert_allclose(frame.score_a, expected.score_a, atol=5.1e-11, rtol=0)
    np.testing.assert_allclose(frame.score_b, expected.score_b, atol=5.1e-11, rtol=0)
    assert frame.returned.tolist() == expected.returned.tolist()
    pd.testing.assert_frame_equal(expected, generator.make_data())
    assert not expected.equals(generator.make_data(2027))


def test_paired_deterministic_and_contains_estimate(ev, frame):
    args = (frame.returned, frame.score_a, frame.score_b, brier_score_loss)
    first = ev.paired_bootstrap(*args, n_boot=399, seed=17)
    assert first == ev.paired_bootstrap(*args, n_boot=399, seed=17)
    assert first["low"] < first["delta"] < first["high"]
    expected = brier_score_loss(frame.returned, frame.score_a) - brier_score_loss(frame.returned, frame.score_b)
    assert first["delta"] == pytest.approx(expected)


def test_same_predictions_degenerate(ev):
    result = ev.paired_bootstrap([0, 1, 1, 0], [0.1, 0.6, 0.8, 0.2],
                                [0.1, 0.6, 0.8, 0.2], brier_score_loss, 199, 8)
    assert result == {"delta": 0.0, "low": 0.0, "high": 0.0}


def test_shared_indices_for_custom_loss(ev):
    # Different probabilities, but rowwise loss difference is always 0.1.
    loss = lambda y, p: float(np.mean(p))
    result = ev.paired_bootstrap([0, 1, 0, 1], [0.2, 0.3, 0.4, 0.5],
                                [0.1, 0.2, 0.3, 0.4], loss, 199, 4)
    np.testing.assert_allclose(list(result.values()), 0.1, atol=1e-14)


def test_paired_narrower_than_unpaired(ev, frame):
    y, a, b = (frame[c].to_numpy() for c in ["returned", "score_a", "score_b"])
    paired = ev.paired_bootstrap(y, a, b, ev.brier, 599, 2026)
    rng = np.random.default_rng(2026)
    unpaired = []
    for _ in range(599):
        ia = rng.integers(0, len(y), len(y))
        ib = rng.integers(0, len(y), len(y))
        unpaired.append(np.mean((y[ia]-a[ia])**2) - np.mean((y[ib]-b[ib])**2))
    low, high = np.quantile(unpaired, [0.025, 0.975])
    assert paired["high"] - paired["low"] < high - low


def test_slice_regression_and_tiny_groups(report):
    slices = report["slices"].set_index("slice")
    bad = slices.loc[BAD]
    assert bad.status == "regression" and bad.high < -0.01
    tiny = slices.loc[slices.index.str.startswith("category=tiny_")]
    assert len(tiny) == 3 and (tiny.n == 20).all()
    assert set(tiny.status) == {"insufficient_data"}
    assert tiny[["delta", "low", "high", "p_value", "p_adjusted"]].isna().all().all()


def test_multiple_comparisons_remove_noise_alerts(report):
    slices = report["slices"]
    nulls = slices[slices.slice.str.startswith("category=noise_")]
    raw_bad = (nulls.delta < 0) & (nulls.p_value < 0.05)
    assert raw_bad.any(), "Frozen teaching sample must exhibit a raw false alert"
    assert not ((nulls.delta < 0) & (nulls.p_adjusted < 0.05)).any()
    assert not (nulls.status == "regression").any()


def test_slice_metrics_and_boundary(ev):
    data = pd.DataFrame({"returned": [0, 1, 0, 1, 0],
                         "score_a": [0.5]*5, "score_b": [0.1, 0.9, 0.1, 0.9, 0.1],
                         "group": ["x", "x", "x", "y", "y"]})
    out = ev.slice_report(data, ["group"], 3, n_boot=199).set_index("slice")
    assert out.loc["group=x", "n"] == 3
    assert out.loc["group=x", "brier_a"] == pytest.approx(0.25)
    assert out.loc["group=x", "brier_b"] == pytest.approx(0.01)
    assert out.loc["group=x", "delta"] == pytest.approx(0.24)
    assert out.loc["group=y", "status"] == "insufficient_data"


def test_bonferroni_order_missing_and_empty(ev):
    np.testing.assert_allclose(ev.adjust([0.04, np.nan, 0.001, 0.8], "bonferroni"),
                               [0.12, np.nan, 0.003, 1.0], equal_nan=True)
    assert len(ev.adjust([], "bonferroni")) == 0
    assert ev.adjust([0.0, 1.0]).tolist() == [0.0, 1.0]


def test_manual_calibration_ten_predictions(ev):
    y = [0, 0, 0, 1, 1, 0, 1, 1, 1, 1]
    p = [0.0, 0.1, 0.1, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0]
    result = ev.calibration(y, p, 2)
    bins = result["bins"]
    assert bins.n.tolist() == [5, 5]  # p=0.5 goes to the second bin, p=1 is kept.
    np.testing.assert_allclose(bins.mean_p, [0.16, 0.76])
    np.testing.assert_allclose(bins.fraction, [0.4, 0.8])
    assert result["ece"] == pytest.approx(0.14)


def test_calibration_empty_bins_and_edges(ev):
    result = ev.calibration([0, 1, 0], [0.0, 1.0, 0.5], 4)
    assert result["bins"].n.tolist() == [1, 0, 1, 1]
    assert np.isnan(result["bins"].loc[1, "mean_p"])
    assert result["ece"] == pytest.approx(1/6)


def test_reject_then_accept_without_mandatory_slice(ev, report):
    rule = json.loads((LAB / "rule.json").read_text())
    decision = ev.release_decision(report, rule)
    assert decision["release"] is False
    assert len(decision["reasons"]) == 1 and BAD in decision["reasons"][0]
    assert ev.release_decision(report, {**rule, "mandatory_slices": []}) == {"release": True, "reasons": []}


def test_release_exact_boundaries_and_failures(ev):
    slices = pd.DataFrame([{"slice": "group=x", "low": -0.01,
                            "status": "no_regression_evidence"}])
    report = {"overall": {"low": 0.005}, "slices": slices, "ece_b": 0.1}
    rule = {"min_overall_gain": 0.005, "max_slice_drop": 0.01,
            "max_ece": 0.1, "mandatory_slices": ["group=x"]}
    assert ev.release_decision(report, rule)["release"]
    broken = {**report, "overall": {"low": 0.0049}, "ece_b": 0.1001}
    result = ev.release_decision(broken, rule)
    assert not result["release"] and len(result["reasons"]) == 2
    assert any("overall" in r for r in result["reasons"])
    assert any("calibration" in r for r in result["reasons"])


@pytest.mark.parametrize("kind", ["missing", "small", "nan"])
def test_unknown_mandatory_slice_blocks_release(ev, kind):
    status = "insufficient_data" if kind == "small" else "no_regression_evidence"
    slices = pd.DataFrame([{"slice": "group=y" if kind == "missing" else "group=x",
                            "low": np.nan if kind == "nan" else 0.0, "status": status}])
    report = {"overall": {"low": 0.02}, "slices": slices, "ece_b": 0.01}
    rule = {"min_overall_gain": 0.005, "max_slice_drop": 0.01,
            "max_ece": 0.1, "mandatory_slices": ["group=x"]}
    result = ev.release_decision(report, rule)
    assert not result["release"] and "group=x" in result["reasons"][0]


@pytest.mark.parametrize("function", ["paired_bootstrap", "calibration"])
@pytest.mark.parametrize("y,p", [([], []), ([0, 1], [0.1]), ([0, 2], [0.1, 0.2]),
                                 ([0, 1], [0.1, np.nan]), ([0, 1], [-0.1, 0.7])])
def test_invalid_arrays(ev, function, y, p):
    with pytest.raises(ValueError):
        if function == "paired_bootstrap":
            ev.paired_bootstrap(y, p, p, ev.brier)
        else:
            ev.calibration(y, p, 10)


def test_invalid_settings(ev):
    with pytest.raises(ValueError):
        ev.paired_bootstrap([0, 1], [0.1, 0.2], [0.2, 0.3], ev.brier, 1)
    with pytest.raises(ValueError):
        ev.calibration([0, 1], [0.1, 0.2], 0)
    with pytest.raises(ValueError):
        ev.adjust([-0.1, 0.4])
    with pytest.raises(ValueError):
        ev.adjust([0.1], "unknown")


def test_second_seed_without_hardcoded_metrics(ev, generator):
    data = generator.make_data(2027)
    out = ev.slice_report(data, [("account_group", "payment_method")], 80, 199)
    assert out.set_index("slice").loc[BAD, "status"] == "regression"
    overall = ev.paired_bootstrap(data.returned, data.score_a, data.score_b, ev.brier, 199)
    assert overall["low"] > 0
