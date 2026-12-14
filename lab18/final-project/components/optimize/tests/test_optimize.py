import copy
from unittest.mock import patch

import numpy as np
import pytest
import pandas as pd
import torch
from torch import nn

from data.make_data import FEATURES, make_data
from src.common import ReturnNet, fit, make_session, parameter_count, quality, size_bytes


def test_generator_deterministic_and_closed_windows():
    a, b = make_data(), make_data()
    seen = set()
    for name, n in [("train", 4096), ("valid", 2048), ("test", 2048)]:
        frame = a[name]
        assert frame.equals(b[name]) and len(frame) == n
        assert not seen.intersection(frame.order_id)
        seen.update(frame.order_id)
        assert len(FEATURES) == 16 and frame[FEATURES].notna().all().all()
        assert (frame.delivered_at + pd.Timedelta(days=60)
                <= pd.Timestamp("2026-10-01", tz="UTC")).all()
        mask = (frame.is_footwear == 1) & (frame.size_risk >= 0.65)
        assert frame.loc[mask, "returned"].nunique() == 2


def test_benchmark_warmup_excluded_and_real_calls(impl):
    calls = []
    clock = [0]
    def fn(x):
        assert not torch.is_grad_enabled()
        assert torch.get_num_threads() == 1
        calls.append(len(x))
        # Warmup has a huge duration. Timed durations then 1,2,3,4 ms.
        k = (len(calls) - 1) % 7
        clock[0] += (1000 if k < 3 else k - 2) * 1_000_000
        return x[:, 0]
    with patch("time.perf_counter_ns", side_effect=lambda: clock[0]), \
         patch.object(impl, "perf_counter_ns", side_effect=lambda: clock[0], create=True):
        rows = impl.benchmark(fn, torch.ones(8, 16), [1, 8], warmup=3, repeats=4)
    assert calls == [1] * 7 + [8] * 7
    for row, b in zip(rows, [1, 8]):
        assert row["batch_size"] == b
        assert row["median_ms"] == pytest.approx(2.5)
        assert row["p95_ms"] == pytest.approx(3.85)
        assert row["rows_per_second"] == pytest.approx(b * 400)


def test_benchmark_positive_and_restores_state(impl):
    model = ReturnNet().train()
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        row = impl.benchmark(model, torch.ones(32, 16), [32], warmup=2, repeats=5)[0]
        assert 0 < row["median_ms"] <= row["p95_ms"]
        assert model.training and torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(old_threads)


@pytest.mark.parametrize("kwargs", [{"warmup": 0}, {"repeats": 1}, {"threads": 0}])
def test_benchmark_invalid(impl, kwargs):
    with pytest.raises(ValueError):
        impl.benchmark(ReturnNet(), torch.ones(4, 16), [1], **kwargs)


@pytest.mark.parametrize("sizes", [[], [0], [5]])
def test_benchmark_invalid_batch(impl, sizes):
    with pytest.raises(ValueError):
        impl.benchmark(ReturnNet(), torch.ones(4, 16), sizes)


def test_benchmark_restores_on_error(impl):
    class Broken(nn.Module):
        def forward(self, x):
            assert not self.training
            raise RuntimeError("broken")
    model = Broken().train()
    old = torch.get_num_threads()
    try:
        impl.benchmark(model, torch.ones(4, 16), [1])
    except NotImplementedError:
        raise
    except RuntimeError as exc:
        assert str(exc) == "broken"
    else:
        pytest.fail("The callable's error must propagate")
    assert model.training and torch.get_num_threads() == old


def test_onnx_dynamic_batches_parity_and_source_unchanged(impl, trained, data):
    source = copy.deepcopy(trained).train()
    before = copy.deepcopy(source.state_dict())
    blob = impl.export_onnx(source)
    assert isinstance(blob, bytes) and source.training
    session = make_session(blob)
    for b in [1, 7, 32, 128]:
        x = data["valid"]["x"][:b]
        with torch.inference_mode():
            expected = trained(x).numpy()
        actual = impl.run_onnx(session, x)
        assert isinstance(actual, np.ndarray) and actual.shape == (b,)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    assert all(torch.equal(before[k], source.state_dict()[k]) for k in before)


def test_int8_smaller_actual_file_and_quality(impl, trained, data, tmp_path):
    before = copy.deepcopy(trained.state_dict())
    q = impl.quantize_dynamic(trained)
    for name, m in [("fp32", trained), ("int8", q)]:
        torch.save(m.state_dict(), tmp_path / f"{name}.pt")
    assert (tmp_path / "int8.pt").stat().st_size < (tmp_path / "fp32.pt").stat().st_size
    assert q.hidden.weight().dtype == torch.qint8
    assert q.middle.weight().dtype == torch.qint8
    assert q.output.weight().dtype == torch.qint8
    with torch.inference_mode():
        result = q(data["valid"]["x"][:32])
    assert result.shape == (32,) and torch.isfinite(result).all()
    qa, qb = quality(trained, data["valid"]), quality(q, data["valid"])
    assert qa["quality"] - qb["quality"] < 0.015
    assert all(qa["slice_quality"][k] - qb["slice_quality"][k] < 0.015
               for k in qa["slice_quality"])
    assert all(torch.equal(before[k], trained.state_dict()[k]) for k in before)


def test_pruning_real_matrices_and_retained_neuron_semantics(impl):
    model = ReturnNet(n_features=2, hidden=4, second=2)
    with torch.no_grad():
        model.hidden.weight.copy_(torch.tensor([[1., 0.], [4., 0.], [2., 0.], [3., 0.]]))
        model.hidden.bias.zero_()
        model.middle.weight.fill_(1)
    before = copy.deepcopy(model.state_dict())
    out = impl.prune_structured(model, 0.5)
    assert out.hidden.weight.shape == (2, 2)
    assert out.middle.weight.shape == (2, 2)
    assert parameter_count(out) < parameter_count(model)
    torch.testing.assert_close(out.hidden.weight, model.hidden.weight[[1, 3]])
    torch.testing.assert_close(out.middle.weight, model.middle.weight[:, [1, 3]])
    x = torch.tensor([[1., 0.], [-1., 2.]])
    with torch.no_grad():
        hidden = torch.relu(model.hidden(x))[:, [1, 3]]
        expected = model.output(torch.relu(nn.functional.linear(
            hidden, model.middle.weight[:, [1, 3]], model.middle.bias))).squeeze(-1)
    torch.testing.assert_close(out(x), expected)
    assert out(x).shape == (2,)
    assert all(torch.equal(before[k], model.state_dict()[k]) for k in before)


def test_pruning_ties_and_finetuning(impl, trained, data):
    model = ReturnNet(2, 4, 2)
    with torch.no_grad():
        model.hidden.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]))
        model.hidden.bias.fill_(0)
        model.middle.weight.fill_(1)
    tied = impl.prune_structured(model, 0.5)
    torch.testing.assert_close(tied.hidden.weight, model.hidden.weight[:2])
    small = impl.prune_structured(trained, 0.5)
    assert small.hidden.out_features == 128
    assert parameter_count(small) == 18817
    old = small.hidden.weight.detach().clone()
    fit(small, data["train"], epochs=3, lr=0.0003)
    assert not torch.equal(old, small.hidden.weight)
    assert torch.isfinite(small(data["valid"]["x"][:7])).all()
    assert size_bytes(small) < size_bytes(trained)


@pytest.mark.parametrize("ratio", [-0.1, 1, float("nan"), float("inf")])
def test_pruning_invalid_ratio(impl, ratio):
    with pytest.raises(ValueError):
        impl.prune_structured(ReturnNet(), ratio)


def test_pruning_zero_and_nearly_all(impl):
    model = ReturnNet(2, 4, 2).eval()
    x = torch.randn(3, 2)
    torch.testing.assert_close(impl.prune_structured(model, 0)(x), model(x))
    assert impl.prune_structured(model, 0.99).hidden.out_features == 1


def manual_rows():
    return [
        {"name": "baseline", "quality": 0.82, "slice_quality": {"size": 0.80},
         "median_ms": 0.20, "p95_ms": 0.25},
        {"name": "bad_slice", "quality": 0.83, "slice_quality": {"size": 0.76},
         "median_ms": 0.03, "p95_ms": 0.04},
        {"name": "good", "quality": 0.81, "slice_quality": {"size": 0.79},
         "median_ms": 0.07, "p95_ms": 0.09},
        {"name": "bad_overall", "quality": 0.78, "slice_quality": {"size": 0.81},
         "median_ms": 0.04, "p95_ms": 0.05},
        {"name": "tail", "quality": 0.82, "slice_quality": {"size": 0.80},
         "median_ms": 0.05, "p95_ms": 0.40},
    ]


def test_choose_manual_slice_latency_and_no_mutation(impl):
    rows = manual_rows()
    before = copy.deepcopy(rows)
    assert impl.choose(rows, 0.015, 0.30)["name"] == "good"
    assert impl.choose(rows, 0.015, 0.02) is None
    assert impl.choose(rows, 0, 0.30)["name"] == "baseline"
    assert rows == before


def test_choose_boundaries_missing_nonfinite_and_ties(impl):
    base, _, good, *_ = manual_rows()
    assert impl.choose([base, good], 0.01, 0.09)["name"] == "good"
    for field, value in [("quality", None), ("quality", "unknown"),
                         ("quality", np.nan), ("quality", np.inf),
                         ("median_ms", 0), ("p95_ms", np.inf),
                         ("p95_ms", 0.01), ("slice_quality", {}),
                         ("slice_quality", {"size": np.nan}), ("slice_quality", None),
                         ("slice_quality", {"size": None})]:
        bad = {**good, field: value}
        assert impl.choose([base, bad], 0.015, 0.30)["name"] == "baseline"
    extra_slice = copy.deepcopy(base)
    extra_slice["slice_quality"]["new"] = 0.9
    assert impl.choose([extra_slice, good], 0.015, 0.30)["name"] == "baseline"
    tied = {**good, "name": "a_good"}
    assert impl.choose([base, good, tied], 0.015, 0.30)["name"] == "a_good"


@pytest.mark.parametrize("drop,budget", [(-1, .3), (.01, 0), (np.nan, .3), (.01, np.inf)])
def test_choose_bad_budgets(impl, drop, budget):
    with pytest.raises(ValueError):
        impl.choose(manual_rows(), drop, budget)


def test_choose_missing_or_invalid_baseline(impl):
    base = manual_rows()[0]
    for rows in [[], [base, base], [{**base, "quality": np.nan}],
                 [{**base, "slice_quality": {}}]]:
        with pytest.raises(ValueError):
            impl.choose(rows, .015, .30)
