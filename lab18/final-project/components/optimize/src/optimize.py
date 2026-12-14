"""Implement these six functions; shared infrastructure is already provided."""
from __future__ import annotations

from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import io
import math
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from src.common import ReturnNet


def benchmark(model_fn, inputs, batch_sizes, *, warmup=20, repeats=100, threads=1):
    """CPU synchronous callable: Tensor[B,16] -> Tensor/ndarray[B] logits.

    Return list of {batch_size, median_ms, p95_ms, rows_per_second}.
    For each B use inputs[:B].contiguous(), prepare it OUTSIDE the timer.
    Make warmup untimed calls, then repeats individually timed calls with
    perf_counter_ns. p95=np.quantile(times_ms, .95); throughput=B*1000/median.
    Use inference_mode, set torch threads and restore the previous setting.
    If callable is an nn.Module, set eval and restore its training flag.
    Reject empty/out-of-range batches, warmup<1, repeats<2 or threads<1.
    Only CPU is supported. Session creation must happen before this function.
    """
    if warmup < 1 or repeats < 2 or threads < 1 or not batch_sizes:
        raise ValueError("invalid benchmark settings")
    if inputs.device.type != "cpu" or any(not 1 <= b <= len(inputs) for b in batch_sizes):
        raise ValueError("invalid CPU batches")
    old_threads = torch.get_num_threads()
    is_module = isinstance(model_fn, nn.Module)
    was_training = model_fn.training if is_module else None
    rows = []
    try:
        torch.set_num_threads(threads)
        if is_module:
            model_fn.eval()
        with torch.inference_mode():
            for batch in batch_sizes:
                x = inputs[:batch].contiguous()
                for _ in range(warmup):
                    model_fn(x)
                times = []
                for _ in range(repeats):
                    start = perf_counter_ns()
                    model_fn(x)
                    times.append((perf_counter_ns() - start) / 1e6)
                median = float(np.median(times))
                rows.append({"batch_size": batch, "median_ms": median,
                             "p95_ms": float(np.quantile(times, .95)),
                             "rows_per_second": batch * 1000 / median})
    finally:
        if is_module:
            model_fn.train(was_training)
        torch.set_num_threads(old_threads)
    return rows


def export_onnx(model):
    """Return self-contained ONNX bytes; do not write files or mutate model.

    Model is the supplied fp32 ReturnNet. CPU, eval, opset 17, dynamo=False;
    input features float32[B,16], output logits float32[B], dynamic batch.
    Use an in-memory buffer. No quantized-model export is required.
    """
    was_training = model.training
    buffer = io.BytesIO()
    try:
        model.eval()
        with torch.inference_mode():
            torch.onnx.export(model, torch.zeros(2, 16, dtype=torch.float32),
                              buffer, opset_version=17, dynamo=False,
                              input_names=["features"], output_names=["logits"],
                              dynamic_axes={"features": {0: "batch"},
                                            "logits": {0: "batch"}})
    finally:
        model.train(was_training)
    return buffer.getvalue()


def run_onnx(session, inputs):
    """Reuse an existing CPU ORT session; return ndarray[B] logits.

    Convert CPU Tensor inputs to contiguous float32 ndarray, pass features
    to session.run and select logits. Do not recreate the session here.
    fp32 parity is checked with np.testing.assert_allclose(atol=1e-5, rtol=1e-4).
    """
    array = np.ascontiguousarray(inputs.detach().cpu().numpy(), dtype=np.float32)
    return np.asarray(session.run(["logits"], {"features": array})[0]).reshape(-1)


def quantize_dynamic(model):
    """Return independent CPU eval copy with all nn.Linear dynamically int8.

    Use torch.ao.quantization.quantize_dynamic, dtype=torch.qint8.
    Input/output remain float32. Do not mutate the baseline. File size is
    measured by serializing state_dict, including packed weights and metadata.
    """
    source = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(source, {nn.Linear}, dtype=torch.qint8)


def prune_structured(model, ratio):
    """Physically shrink FIRST hidden layer; return a fresh fp32 ReturnNet.

    Keep max(1, H-floor(H*ratio)) units, finite 0<=ratio<1, else ValueError.
    Importance=(sum(abs(incoming weights))+abs(bias))*sum(abs(outgoing weights)).
    Rank descending; ties keep the lower original index. Copy selected rows
    of hidden.weight/bias and matching columns of middle.weight. Keep selected
    indices in original order; copy middle.bias and the entire output layer.
    Never change source. Fine-tuning is a separate supplied fit() step.
    """
    if not isinstance(ratio, (float, int)) or not math.isfinite(ratio) or not 0 <= ratio < 1:
        raise ValueError("ratio must be finite in [0, 1)")
    hidden = model.hidden.out_features
    keep_count = max(1, hidden - math.floor(hidden * ratio))
    with torch.no_grad():
        incoming = model.hidden.weight.abs().sum(1) + model.hidden.bias.abs()
        outgoing = model.middle.weight.abs().sum(0)
        scores = (incoming * outgoing).tolist()
        selected = sorted(sorted(range(hidden), key=lambda i: (-scores[i], i))[:keep_count])
        result = ReturnNet(model.hidden.in_features, keep_count, model.middle.out_features)
        result.hidden.weight.copy_(model.hidden.weight[selected])
        result.hidden.bias.copy_(model.hidden.bias[selected])
        result.middle.weight.copy_(model.middle.weight[:, selected])
        result.middle.bias.copy_(model.middle.bias)
        result.output.load_state_dict(model.output.state_dict())
    result.train(model.training)
    return result


def choose(results, max_quality_drop, latency_budget):
    """Return fastest eligible row, or None; never change input rows.

    Each dict: name, quality (ROC AUC, higher is better), slice_quality
    {slice_name: ROC AUC}, median_ms, p95_ms. All rows refer to batch=32.
    Exactly one row named baseline defines reference quality and mandatory
    slice keys. Missing/empty/nonfinite baseline quality -> ValueError.
    Allow absolute AUC drop <= max_quality_drop overall AND on every mandatory
    slice. Equality passes (floating tolerance 1e-12). Missing/None/non-numeric/NaN/inf candidate
    metrics reject candidate, as do median<=0, p95<median, p95>latency_budget.
    Minimize (median_ms, p95_ms, name) among eligible rows, including baseline.
    Missing/duplicate baseline or invalid budgets -> ValueError. Budgets must
    be finite, quality drop>=0, latency>0. Test and held-out labels are NOT
    inputs: choice uses validation only.
    """
    def number(value):
        return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and math.isfinite(value)

    if not number(max_quality_drop) or max_quality_drop < 0 or not number(latency_budget) or latency_budget <= 0:
        raise ValueError("invalid budgets")
    bases = [row for row in results if row.get("name") == "baseline"]
    if len(bases) != 1:
        raise ValueError("expected one baseline")
    base = bases[0]
    slices = base.get("slice_quality")
    if not number(base.get("quality")) or not isinstance(slices, dict) or not slices or not all(number(v) for v in slices.values()):
        raise ValueError("invalid baseline quality")
    eligible = []
    for row in results:
        q, slice_q = row.get("quality"), row.get("slice_quality")
        median, p95 = row.get("median_ms"), row.get("p95_ms")
        if not (number(q) and isinstance(slice_q, dict) and
                all(number(slice_q.get(k)) for k in slices) and
                number(median) and number(p95)):
            continue
        if (median <= 0 or p95 < median or p95 > latency_budget or
            base["quality"] - q > max_quality_drop + 1e-12 or
            any(slices[k] - slice_q[k] > max_quality_drop + 1e-12 for k in slices)):
            continue
        eligible.append(row)
    return min(eligible, key=lambda row: (row["median_ms"], row["p95_ms"], row["name"])) if eligible else None


if __name__ == "__main__":
    from src.experiment import main
    main(sys.modules[__name__])
