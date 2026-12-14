"""Provided infrastructure: CPU setup, model, training and evaluation.

Students implement only optimize.py. No reference imports here.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import io
import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

from data.make_data import FEATURES, make_data

SEED = 2026
SLICE = "footwear_size_risk"


def setup():
    torch.set_num_threads(1)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if "x86" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "x86"
    elif "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    else:
        raise RuntimeError("A CPU quantization engine (x86 or qnnpack) is required")


class ReturnNet(nn.Module):
    def __init__(self, n_features=16, hidden=256, second=128):
        super().__init__()
        self.hidden = nn.Linear(n_features, hidden)
        self.middle = nn.Linear(hidden, second)
        self.output = nn.Linear(second, 1)

    def forward(self, x):
        return self.output(torch.relu(self.middle(torch.relu(self.hidden(x))))).squeeze(-1)


def load_data():
    frames = make_data()
    train = frames["train"][FEATURES].to_numpy(dtype=np.float32)
    mean = train.mean(0)
    scale = train.std(0)
    scale[scale == 0] = 1
    data = {}
    for split, frame in frames.items():
        data[split] = {
            "x": torch.from_numpy(((frame[FEATURES].to_numpy(dtype=np.float32)
                                    - mean) / scale).astype(np.float32)),
            "y": torch.tensor(frame.returned.to_numpy(), dtype=torch.float32),
            "slice": ((frame.is_footwear == 1) & (frame.size_risk >= 0.65)).to_numpy(),
        }
    return data


def fit(model, train, *, epochs, lr, seed=SEED):
    """Fixed protocol, train only; mutate and return model in eval mode."""
    rng = torch.Generator().manual_seed(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    for _ in range(epochs):
        for idx in torch.randperm(len(train["x"]), generator=rng).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(train["x"][idx]), train["y"][idx])
            loss.backward()
            optimizer.step()
    return model.eval()


def baseline(train):
    return fit(ReturnNet(), train, epochs=12, lr=0.001)


def make_session(onnx_bytes):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(onnx_bytes, sess_options=options,
                                providers=["CPUExecutionProvider"])


def quality(model_fn, part):
    # Match the benchmark's batch=32: dynamic int8 depends on the input range.
    with torch.inference_mode():
        chunks = [np.asarray(model_fn(x)) for x in part["x"].split(32)]
    scores = np.concatenate(chunks)
    y, mask = part["y"].numpy(), part["slice"]
    return {"quality": float(roc_auc_score(y, scores)),
            "slice_quality": {SLICE: float(roc_auc_score(y[mask], scores[mask]))}}


def size_bytes(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
