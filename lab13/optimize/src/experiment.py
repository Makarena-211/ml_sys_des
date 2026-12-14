"""One identical experiment driver for the student's and reference functions."""
from __future__ import annotations

import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime
import pandas as pd
import sklearn
import torch

from src.common import (SEED, baseline, fit, load_data, make_session,
                        parameter_count, quality, setup, size_bytes)

BATCHES = [1, 32, 128]
MAX_DROP = 0.015
LATENCY_BUDGET_MS = 0.30


def run(impl):
    setup()
    start = perf_counter()
    data = load_data()
    base = baseline(data["train"])
    blob = impl.export_onnx(base)
    session = make_session(blob)
    parity = 0.0
    with torch.inference_mode():
        for batch in BATCHES:
            x = data["valid"]["x"][:batch]
            expected, actual = base(x).numpy(), impl.run_onnx(session, x)
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
            parity = max(parity, float(np.max(np.abs(actual - expected))))
    quantized = impl.quantize_dynamic(base)
    pruned = impl.prune_structured(base, 0.5)
    before_finetune = quality(pruned, data["valid"])
    fit(pruned, data["train"], epochs=3, lr=0.0003)
    models = {"baseline": base, "onnx": lambda x: impl.run_onnx(session, x),
              "int8": quantized, "pruned": pruned}
    sizes = {"baseline": size_bytes(base), "onnx": len(blob),
             "int8": size_bytes(quantized), "pruned": size_bytes(pruned)}
    parameters = {"baseline": parameter_count(base), "onnx": parameter_count(base),
                  "int8": None, "pruned": parameter_count(pruned)}
    rows, timings = [], []
    for name, fn in models.items():
        q = quality(fn, data["valid"])
        measures = impl.benchmark(fn, data["valid"]["x"], BATCHES)
        timings.extend([{"name": name, **m} for m in measures])
        batch32 = next(m for m in measures if m["batch_size"] == 32)
        rows.append({"name": name, **q, **batch32, "size_bytes": sizes[name],
                     "parameters": parameters[name]})
    chosen = impl.choose(rows, MAX_DROP, LATENCY_BUDGET_MS)
    # The test split is evaluated only after the validation choice is frozen.
    test = {"baseline": quality(base, data["test"])}
    if chosen is not None and chosen["name"] != "baseline":
        test[chosen["name"]] = quality(models[chosen["name"]], data["test"])
    return {"seed": SEED, "versions": {"python": platform.python_version(),
                "torch": torch.__version__, "onnx": onnx.__version__,
                "onnxruntime": onnxruntime.__version__, "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__},
            "quantization_engine": torch.backends.quantized.engine,
            "warmup": 20, "repeats": 100, "threads": 1,
            "max_quality_drop": MAX_DROP, "latency_budget_ms": LATENCY_BUDGET_MS,
            "parity_max_abs": parity, "pruned_before_finetune": before_finetune,
            "validation": rows, "benchmarks": timings,
            "chosen": None if chosen is None else chosen["name"],
            "test": test, "elapsed_seconds": perf_counter() - start}


def main(impl):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    result = run(impl)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
