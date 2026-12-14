import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency, ks_2samp


def test_psi_identity_and_strength(impl):
    # Детерминированная сетка устраняет случайную немонотонность малой выборки.
    ref = np.linspace(-3, 3, 10001)
    values = [impl.psi(ref, ref + shift, 10) for shift in (0, 0.4, 1.2, 2.4)]
    assert values[0] == pytest.approx(0, abs=1e-14)
    assert all(a < b for a, b in zip(values, values[1:]))


def test_psi_manual_fixed_edges_and_smoothing(impl):
    ref = np.array([0., 1., 2., 3.])
    cur = np.array([-100., -99., -98., -97.])
    # Медиана ref=1.5: эталон [2,2], текущее окно [4,0].
    p = np.array([2.5, 2.5]) / 5
    q = np.array([4.5, 0.5]) / 5
    expected = np.sum((q - p) * np.log(q / p))
    assert impl.psi(ref, cur, 2) == pytest.approx(expected)


def test_psi_constant_reference_and_empty_bins(impl):
    assert impl.psi(np.zeros(100), np.zeros(100), 10) == pytest.approx(0)
    value = impl.psi(np.zeros(100), -np.ones(100), 10)
    assert np.isfinite(value) and value > 1
    assert np.isfinite(impl.psi(np.arange(100), np.full(100, 1e9), 20))


@pytest.mark.parametrize("ref,cur,bins", [([], [1], 10), ([1], [np.nan], 10),
                                          ([np.inf], [1], 10), ([1], [1], 1)])
def test_bad_psi_inputs(impl, ref, cur, bins):
    with pytest.raises(ValueError):
        impl.psi(ref, cur, bins)


def test_ks_matches_scipy(impl):
    a, b = np.linspace(-2, 2, 300), np.linspace(-1, 3, 250)
    expected = ks_2samp(a, b, method="asymp")
    actual = impl.ks_test(a, b)
    assert actual["statistic"] == pytest.approx(expected.statistic)
    assert actual["p_value"] == pytest.approx(expected.pvalue)
    assert impl.ks_test(a, a)["p_value"] == pytest.approx(1)


def test_chi2_keeps_new_category(impl):
    a = ["card"] * 60 + ["wallet"] * 40
    b = ["card"] * 48 + ["wallet"] * 32 + ["new"] * 20
    expected = chi2_contingency([[60, 40, 0], [48, 32, 20]], correction=False)
    result = impl.chi2_test(a, b)
    assert result["statistic"] == pytest.approx(expected.statistic)
    assert result["p_value"] == pytest.approx(expected.pvalue)
    assert result["tv"] == pytest.approx(0.2)
    assert impl.chi2_test(["x"] * 30, ["x"] * 50)["p_value"] == 1


@pytest.mark.parametrize("a,b", [([], ["a"]), (["a", None], ["a"]),
                                  (["a"] * 100, ["a"] * 99 + ["rare"])])
def test_chi2_rejects_invalid_or_sparse(impl, a, b):
    with pytest.raises(ValueError):
        impl.chi2_test(a, b)


def test_bonferroni_with_nan(impl):
    np.testing.assert_allclose(impl.adjust_pvalues([0.003, np.nan, 0.5, 1.0]),
                               [0.009, np.nan, 1.0, 1.0], equal_nan=True)
    assert np.isnan(impl.adjust_pvalues([np.nan])[0])


@pytest.mark.parametrize("p", [[-0.1], [1.1], [np.inf], [[0.1]]])
def test_bad_p_values(impl, p):
    with pytest.raises(ValueError):
        impl.adjust_pvalues(p)


def test_domain_shift_and_null(impl):
    rng = np.random.default_rng(812)
    ref, same, changed = [rng.normal(size=(900, 2)) for _ in range(3)]
    ref[:, 1] = 0.95 * ref[:, 0] + 0.3 * ref[:, 1]
    same[:, 1] = 0.95 * same[:, 0] + 0.3 * same[:, 1]
    changed[:, 1] = -0.95 * changed[:, 0] + 0.3 * changed[:, 1]
    assert 0.4 < impl.domain_classifier_auc(ref, same) < 0.6
    assert impl.domain_classifier_auc(ref, changed) > 0.85


def test_domain_never_scores_training_rows(impl, monkeypatch):
    rng = np.random.default_rng(221)
    a, b = rng.normal(size=(90, 2)), rng.normal(size=(90, 2))
    calls = []

    class AuditedClassifier:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y):
            self.seen = set(map(tuple, x))
            calls.append(len(x))
            return self

        def predict_proba(self, x):
            assert not self.seen.intersection(map(tuple, x)), "train leakage"
            return np.full((len(x), 2), 0.5)

    monkeypatch.setattr(impl, "HistGradientBoostingClassifier", AuditedClassifier)
    assert impl.domain_classifier_auc(a, b) == pytest.approx(0.5)
    assert calls == [120, 120, 120]


def test_invalid_domain_input(impl):
    with pytest.raises(ValueError):
        impl.domain_classifier_auc(np.zeros((100, 2)), np.zeros((100, 3)))


def test_included_data_are_reproducible(generator, data):
    fresh = generator.make_data()
    for name in fresh:
        got = data[name].copy()
        for col in ("predicted_at", "as_of", "available_at"):
            if col in got:
                got[col] = pd.to_datetime(got[col], utc=True).astype("datetime64[ns, UTC]")
                fresh[name][col] = fresh[name][col].astype("datetime64[ns, UTC]")
        pd.testing.assert_frame_equal(got, fresh[name], check_exact=False, atol=1e-8, rtol=1e-10)
