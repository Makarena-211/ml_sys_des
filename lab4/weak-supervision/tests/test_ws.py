import math

import pandas as pd
import pytest

M, B, N = "маломерит", "большемерит", "нет"


@pytest.fixture(scope="module")
def data(data_dir):
    return {
        name: pd.read_csv(data_dir / f"{name}.csv")
        for name in ["dev", "test", "unlabeled", "llm_labels"]
    }


def test_lf_summary_on_small_matrix(ws):
    matrix = pd.DataFrame(
        {
            "a": [M, M, None, None],
            "b": [M, None, B, None],
            "c": [N, None, None, None],
        }
    )
    gold = pd.Series([M, N, B, N])
    summary = ws.lf_summary(matrix, gold)
    assert list(summary.columns) == ["coverage", "overlap", "conflict", "accuracy"]
    assert summary.loc["a", "coverage"] == pytest.approx(0.5)
    assert summary.loc["a", "overlap"] == pytest.approx(0.25)
    assert summary.loc["a", "conflict"] == pytest.approx(0.25)
    assert summary.loc["a", "accuracy"] == pytest.approx(0.5)
    assert summary.loc["b", "accuracy"] == pytest.approx(1.0)
    assert summary.loc["c", "accuracy"] == pytest.approx(0.0)


def test_lf_summary_accuracy_is_nan_without_votes(ws):
    summary = ws.lf_summary(pd.DataFrame({"silent": [None, None]}), pd.Series([M, N]))
    assert summary.loc["silent", "coverage"] == 0
    assert math.isnan(summary.loc["silent", "accuracy"])


def test_majority_vote(ws):
    matrix = pd.DataFrame(
        {"a": [M, M, None, B], "b": [M, N, None, None], "c": [None, None, None, B]}
    )
    votes = list(ws.majority_vote(matrix))
    assert votes[0] == M
    assert votes[1] is None or pd.isna(votes[1])  # tie
    assert votes[2] is None or pd.isna(votes[2])  # no votes
    assert votes[3] == B


def test_route_to_humans(ws):
    weak = [M, None, B, N]
    llm = [M, M, N, None]
    assert list(ws.route_to_humans(weak, llm)) == [False, True, True, True]


def test_evaluate_counts_missing_answers_as_errors(ws):
    result = ws.evaluate([M, B, N, N], [M, None, N, N])
    assert result[f"recall_{B}"] == 0
    assert result[f"recall_{M}"] == 1


def test_labeling_functions_are_useful_on_dev(ws, data):
    lfs = ws.labeling_functions()
    assert len(lfs) >= 5
    dev = data["dev"]
    matrix = ws.apply_lfs(dev["text"], lfs)
    assert set(matrix.stack().dropna().unique()) <= {M, B, N}
    votes = ws.majority_vote(matrix)
    covered = votes.notna()
    assert covered.mean() >= 0.6, (
        "majority vote should label at least 60% of dev reviews"
    )
    assert (votes[covered] == dev["label"][covered]).mean() >= 0.9
    for label in (M, B, N):
        assert (votes == label).any(), f"no rule ever votes {label}"


def test_end_model_beats_gold_only_baseline(ws, data):
    dev, test, unlabeled = data["dev"], data["test"], data["unlabeled"]
    votes = ws.majority_vote(ws.apply_lfs(unlabeled["text"], ws.labeling_functions()))
    covered = votes.notna()
    model = ws.train_end_model(unlabeled["text"][covered], votes[covered])
    weak_f1 = ws.evaluate(test["label"], model.predict(test["text"]))["macro_f1"]
    gold_f1 = ws.evaluate(
        test["label"],
        ws.train_end_model(dev["text"], dev["label"]).predict(test["text"]),
    )["macro_f1"]
    assert weak_f1 >= 0.8
    assert weak_f1 > gold_f1
