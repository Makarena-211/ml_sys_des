import numpy as np
import pandas as pd
import pytest


def _example():
    # as_of 10 июня: 3 июня созрело ровно на границе; 4 июня ещё нет.
    pred = pd.DataFrame({"order_id": ["a", "b", "c", "d"],
                         "predicted_at": ["2026-06-01", "2026-06-01", "2026-06-03", "2026-06-04"],
                         "score": [0.2, 0.4, 0.8, 0.9], "as_of": "2026-06-10"})
    lab = pd.DataFrame({"order_id": ["a", "b", "c", "d"], "y": [0, 1, 1, 1],
                        "available_at": ["2026-06-08", "2026-06-08", "2026-06-10", "2026-06-05"]})
    return pred, lab


def test_maturity_boundary_and_weighted_brier(impl):
    pred, lab = _example()
    result = impl.delayed_performance(pred, lab, 7)
    assert result["n_ready"] == 3
    assert result["overall_brier"] == pytest.approx((0.04 + 0.36 + 0.04) / 3)
    cohorts = result["cohorts"]
    assert cohorts.status.tolist() == ["ready", "ready", "immature"]
    assert np.isnan(cohorts.iloc[-1].brier)  # даже ранняя положительная метка не открывает когорту
    pd.testing.assert_frame_equal(pred, _example()[0])


@pytest.mark.parametrize("mode", ["missing", "late"])
def test_incomplete_cohort_not_just_available_rows(impl, mode):
    pred, lab = _example()
    if mode == "missing":
        lab = lab[lab.order_id != "b"]
    else:
        lab.loc[lab.order_id == "b", "available_at"] = "2026-06-11"
    result = impl.delayed_performance(pred, lab, 7)
    first = result["cohorts"].iloc[0]
    assert first.status == "incomplete" and first.known == 1 and np.isnan(first.brier)
    assert result["n_ready"] == 1 and result["overall_brier"] == pytest.approx(0.04)


def test_generated_cohorts(impl, data):
    result = impl.delayed_performance(data["predictions"], data["labels"], 45)
    assert result["cohorts"].status.value_counts().to_dict() == {"ready": 14, "immature": 5, "incomplete": 1}
    assert result["n_ready"] == 8400
    assert result["cohorts"].query("status != 'ready'").brier.isna().all()


def test_no_ready_is_unknown(impl):
    pred, lab = _example()
    result = impl.delayed_performance(pred, lab, 100)
    assert result["n_ready"] == 0 and np.isnan(result["overall_brier"])


@pytest.mark.parametrize("bad", ["duplicate_prediction", "duplicate_label", "probability", "as_of", "future", "label", "date"])
def test_invalid_performance_input(impl, bad):
    pred, lab = _example()
    if bad == "duplicate_prediction":
        pred = pd.concat([pred, pred.iloc[:1]])
    elif bad == "duplicate_label":
        lab = pd.concat([lab, lab.iloc[:1]])
    elif bad == "probability":
        pred.loc[0, "score"] = 1.2
    elif bad == "as_of":
        pred.loc[0, "as_of"] = "2026-06-11"
    elif bad == "future":
        pred.loc[0, "predicted_at"] = "2026-06-11"
    elif bad == "label":
        lab.loc[0, "y"] = 2
    else:
        pred.loc[0, "predicted_at"] = None
    with pytest.raises(ValueError):
        impl.delayed_performance(pred, lab, 7)
