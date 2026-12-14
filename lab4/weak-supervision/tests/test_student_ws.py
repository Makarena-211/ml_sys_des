import math

import pandas as pd
import pytest


def test_unknown_text_is_abstention(ws):
    assert ws._net_context("совершенно новый текст без размера") is ws.ABSTAIN


def test_conflicting_votes_are_abstention(ws):
    matrix = pd.DataFrame({"small": [ws.MALO], "large": [ws.BOLSHE]})
    vote = ws.majority_vote(matrix).iloc[0]
    assert vote is None or pd.isna(vote)


def test_majority_tie_is_abstention(ws):
    matrix = pd.DataFrame({"a": [ws.MALO], "b": [ws.BOLSHE], "c": [None]})
    assert ws.majority_vote(matrix).iloc[0] is None


def test_evaluate_treats_pd_na_as_an_error(ws):
    result = ws.evaluate([ws.MALO, ws.BOLSHE], [ws.MALO, pd.NA])
    assert result["recall_большемерит"] == 0
    assert math.isfinite(result["macro_f1"])


def test_route_requires_equal_lengths(ws):
    with pytest.raises(ValueError, match="одинаковой длины"):
        ws.route_to_humans([ws.MALO], [ws.MALO, ws.NET])
