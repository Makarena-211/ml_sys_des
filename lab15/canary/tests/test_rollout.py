"""Contract and failure tests shared by student and reference implementations."""
from dataclasses import replace
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from contract import Plan, Rules, SCORE_BINS


def long_window(n=1000, stable_errors=2, canary_errors=2):
    return pd.DataFrame([
        {"version": version, "error": int(i < errors), "latency_ms": 30.0,
         "score": np.nan if i < errors else 0.02}
        for version, errors in (("stable", stable_errors), ("canary", canary_errors))
        for i in range(n)
    ])


def decision(impl, frame, rules=Rules()):
    h = impl.health(frame)
    return impl.decide(h["stable"], h["canary"], rules)


def test_route_digest_and_nested_membership(impl):
    for key in ("u17", "покупатель-42", "u999"):
        bucket = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
        for share in (0, 0.01, 0.05, 0.25, 1):
            expected = "canary" if bucket < share * 2**64 else "stable"
            assert impl.route(key, share) == expected
        assert impl.route(key, 0.05) == impl.route(key, 0.05)
    groups = [{i for i in range(20_000) if impl.route(f"u{i}", share) == "canary"}
              for share in (0.01, 0.05, 0.25, 1)]
    assert all(a <= b for a, b in zip(groups, groups[1:]))
    for group, share in zip(groups, (0.01, 0.05, 0.25, 1)):
        assert abs(len(group) / 20_000 - share) < 0.01


def test_route_across_python_hash_seeds(impl):
    path = Path(impl.__file__)
    code = ("import importlib.util; "
            f"s=importlib.util.spec_from_file_location('r', {str(path)!r}); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "print([m.route(f'u{i}', 0.25) for i in range(25)])")
    outputs = [subprocess.check_output([sys.executable, "-c", code],
               env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1"},
               text=True, timeout=30) for seed in ("1", "99")]
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("key,share", [("", 0.1), (None, 0.1), ("u17", -0.1),
                                        ("u17", 1.1), ("u17", math.nan)])
def test_route_invalid(impl, key, share):
    with pytest.raises(ValueError):
        impl.route(key, share)


def test_health_manual_rates_tail_and_missing_failed_score(impl):
    frame = long_window(100, 1, 2)
    frame.loc[(frame.version == "canary") & (frame.error == 1), "latency_ms"] = 200.0
    frame.loc[frame.index[-10:], "score"] = 0.1
    h = impl.health(frame)
    assert h["canary"]["n"] == 100
    assert h["canary"]["errors"] == 2
    assert h["canary"]["error_rate"] == pytest.approx(0.02)
    assert h["canary"]["review_rate"] == pytest.approx(0.1)
    assert h["canary"]["p99_ms"] == 200.0  # timeouts MUST count
    assert sum(h["canary"]["score_hist"]) == 98


def test_health_histogram_edges_and_psi(impl):
    # One successful observation on each boundary, including 0 and 1.
    frame = pd.DataFrame({"version": ["stable"] * 7 + ["canary"] * 7,
                          "error": 0, "latency_ms": 20.0,
                          "score": list(SCORE_BINS) + [0.0] * 7})
    h = impl.health(frame)
    assert h["stable"]["score_hist"] == [1, 1, 1, 1, 1, 2]
    assert h["canary"]["score_hist"] == [7, 0, 0, 0, 0, 0]
    p = np.array([1.5, 1.5, 1.5, 1.5, 1.5, 2.5]) / 10
    q = np.array([7.5, 0.5, 0.5, 0.5, 0.5, 0.5]) / 10
    assert h["canary"]["psi"] == pytest.approx(((q - p) * np.log(q / p)).sum())
    assert h["stable"]["psi"] == 0
    identical = long_window()
    assert impl.health(identical)["canary"]["psi"] == 0


def test_health_empty_group_is_unknown(impl):
    h = impl.health(long_window().query("version == 'stable'"))
    assert h["canary"]["n"] == h["canary"]["successes"] == 0
    assert h["canary"]["error_rate"] is None
    assert h["canary"]["p99_ms"] is None
    assert h["stable"]["psi"] is h["canary"]["psi"] is None
    assert impl.decide(h["stable"], h["canary"])["decision"] == "wait"


@pytest.mark.parametrize("column,value", [("error", 2), ("version", "typo"),
    ("latency_ms", -1), ("latency_ms", math.inf), ("score", math.nan), ("score", 1.1)])
def test_health_rejects_corrupt_success(impl, column, value):
    frame = long_window()
    frame.loc[5, column] = value
    with pytest.raises(ValueError):
        impl.health(frame)


def test_decide_small_window_never_rolls_back(impl):
    frame = long_window(20, 0, 10)
    frame.loc[frame.version == "canary", "latency_ms"] = 1000.0
    verdict = decision(impl, frame)
    assert verdict["decision"] == "wait"
    assert verdict["reasons"] == ["insufficient_data"]
    assert verdict["error_p"] is None


def test_decide_requires_successes_not_just_requests(impl):
    verdict = decision(impl, long_window(1000, 2, 900))
    assert verdict["decision"] == "wait"
    assert verdict["error_p"] is None


def test_decide_statistical_evidence_and_direction(impl):
    # 3 versus 1 errors: observed delta alone must not trigger rollback.
    rules = replace(Rules(), min_error_delta=0.001)
    mild = decision(impl, long_window(500, 1, 3), rules)
    assert mild["decision"] == "continue"
    assert mild["error_p"] > mild["error_alpha"]
    bad = decision(impl, long_window(1000, 2, 40), rules)
    assert bad["decision"] == "rollback"
    assert "error_rate" in bad["reasons"]
    assert bad["error_p"] < 0.003125
    good = decision(impl, long_window(1000, 40, 2), rules)
    assert good["decision"] == "continue"
    assert good["error_p"] > 0.9


def test_decide_bonferroni_budget_changes_verdict(impl):
    h = impl.health(long_window(1000, 2, 10))
    strict = impl.decide(h["stable"], h["canary"], Rules())
    loose = impl.decide(h["stable"], h["canary"], replace(Rules(), max_looks=1))
    assert strict["error_alpha"] == pytest.approx(0.05 / 16)
    assert strict["decision"] == "continue"
    assert loose["decision"] == "rollback"


def test_decide_zero_errors_is_finite(impl):
    verdict = decision(impl, long_window(1000, 0, 0))
    assert verdict["decision"] == "continue"
    assert verdict["error_p"] == 1.0


def test_decide_collects_all_reasons_and_boundaries(impl):
    h = impl.health(long_window(1000, 2, 40))
    h["canary"].update(p99_ms=101, review_rate=0.02, psi=0.2)
    verdict = impl.decide(h["stable"], h["canary"])
    assert set(verdict["reasons"]) == {"error_rate", "latency_p99", "review_rate", "score_psi"}
    h = impl.health(long_window(1000, 0, 5))
    h["canary"].update(p99_ms=100, review_rate=0.015, psi=0.1)
    assert impl.decide(h["stable"], h["canary"])["decision"] == "continue"
    h["canary"]["psi"] = math.nan
    assert impl.decide(h["stable"], h["canary"])["reasons"] == ["missing_metrics"]


@pytest.mark.parametrize("seed", [2026, 2027])
def test_healthy_reaches_full_traffic_and_holds(impl, generator, seed):
    result = impl.run_rollout(generator(seed=seed))
    assert result["status"] == "promoted"
    assert result["active_share"] == 1
    assert [r["share"] for r in result["journal"]] == [0.01, 0.01, 0.05, 0.05, 0.25, 0.25, 1, 1]
    for row in result["journal"]:
        assert row["reasons"]
        assert row["stable"]["n"] >= 400
        assert row["canary"]["n"] >= 400
    assert result["journal"][-1]["stable"]["n"] == 50_000  # shadow at 100%


@pytest.mark.parametrize("scenario,reason", [("errors", "error_rate"), ("latency", "latency_p99")])
def test_bad_canary_rolls_back_at_first_step(impl, generator, scenario, reason):
    result = impl.run_rollout(generator(scenario))
    assert result["status"] == "rolled_back" and result["active_share"] == 0
    assert len(result["journal"]) == 1
    assert result["journal"][-1]["share"] == 0.01
    assert reason in result["journal"][-1]["reasons"]


def test_slow_drift_is_detected_by_psi_before_capacity(impl, generator):
    result = impl.run_rollout(generator("drift"))
    last = result["journal"][-1]
    assert result["status"] == "rolled_back"
    assert last["reasons"] == ["score_psi"]
    assert 1 < len(result["journal"]) < 8
    assert last["canary"]["review_rate"] < Rules().max_review_rate
    assert last["canary"]["review_rate"] > last["stable"]["review_rate"]


def test_stop_consuming_immediately_after_rollback(impl, generator):
    def stream():
        yield next(generator("errors"))
        raise AssertionError("controller consumed after rollback")
    assert impl.run_rollout(stream())["active_share"] == 0


def test_small_windows_pause_without_promotion(impl, generator):
    result = impl.run_rollout(generator(windows=16, window_size=100))
    assert result["status"] == "paused"
    assert result["active_share"] == 0.01
    assert len(result["journal"]) == 4
    assert "hold_timeout" in result["journal"][-1]["reasons"]
    assert all(r["decision"] == "wait" for r in result["journal"])


def test_end_of_stream_is_explicit(impl):
    result = impl.run_rollout(iter([]))
    assert result["status"] == "paused"
    assert result["journal"][-1]["reasons"] == ["stream_end"]


def test_hold_requires_consecutive_passes(impl, generator, monkeypatch):
    states = iter(["continue", "wait", "continue", "continue"])
    def verdict(*args):
        state = next(states)
        return {"decision": state, "reasons": ["insufficient_data" if state == "wait" else "checks_passed"],
                "error_p": None, "error_alpha": 0.003125}
    monkeypatch.setattr(impl, "decide", verdict)
    result = impl.run_rollout(generator(window_size=1000), Plan(shares=(1.0,)))
    assert result["status"] == "promoted"
    assert len(result["journal"]) == 4
    assert [r["decision"] for r in result["journal"]] == ["wait", "wait", "wait", "continue"]


def test_rollback_during_initial_hold_is_not_delayed(impl, generator):
    plan = Plan(shares=(1.0,), hold_windows=4)
    result = impl.run_rollout(generator("latency", window_size=1000), plan)
    assert len(result["journal"]) == 1
    assert result["status"] == "rolled_back"


@pytest.mark.parametrize("fault", ["duplicate_request", "duplicate_user", "repeated_window",
                                    "missing_column", "empty", "corrupt_unused"])
def test_rollout_rejects_malformed_stream(impl, generator, fault):
    first, second = list(generator(windows=2, window_size=1000))
    if fault == "duplicate_request":
        second.loc[0, "request_id"] = first.loc[0, "request_id"]
    elif fault == "duplicate_user":
        second.loc[0, "user_id"] = first.loc[0, "user_id"]
    elif fault == "repeated_window":
        second["window_id"] = 0
    elif fault == "missing_column":
        second = second.drop(columns="canary_score")
    elif fault == "empty":
        second = second.iloc[:0]
    else:
        second["stable_latency_ms"] = -1.0
    with pytest.raises(ValueError):
        impl.run_rollout(iter([first, second]), Plan(shares=(1.0,)))


def test_generator_is_reproducible_and_valid(generator):
    a = list(generator(windows=2, window_size=100))
    b = list(generator(windows=2, window_size=100))
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)
    assert not pd.concat(a).request_id.duplicated().any()
    assert not a[0].equals(next(generator(seed=2027, window_size=100)))
    assert not a[0].equals(a[1])


def test_plan_rejects_unbounded_or_nonprogressive_schedule():
    with pytest.raises(ValueError):
        Plan(shares=(0.05, 0.01, 1.0))
    with pytest.raises(ValueError):
        Plan(max_windows_per_step=5)
    with pytest.raises(ValueError):
        Plan(hold_windows=5)
    with pytest.raises(ValueError):
        Rules(min_samples=0)
