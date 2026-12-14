"""Student scaffold: implement six TODO functions; helpers are provided.

Checkpoint files are trusted local torch.save artifacts, not a public input format.
Run this module from the lab directory to write reports/results.csv.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import random
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss
import torch
from torch import nn

CATEGORICAL = ["product_id", "seller_id"]
NUMERIC = ["price_rub", "discount", "customer_orders", "size_risk", "delivery_days"]
LAB = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    seed: int = 2026
    epochs: int = 20
    batch_size: int = 256
    emb_dim: int = 8
    base_lr: float = 0.003
    warmup: int = 20
    weight_decay: float = 0.001
    patience: int = 4
    min_delta: float = 0.00001
    stop_after: int | None = None  # Absolute step: simulate an interruption.


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def load_data():
    return {name: pd.read_csv(LAB / "data" / f"{name}.csv")
            for name in ("train", "valid", "test")}


def encode(train, other):
    """Return (train_tensors, other_tensors, state), fitting only on train.

    Tensors: {'cat': int64 [n,2], 'num': float32 [n,5], 'y': float32 [n]}.
    state: maps (sorted strings -> 1..K), mean, scale (ddof=0, zero -> 1),
    cardinalities (K+1, including the frozen zero unknown embedding).
    No missing values are permitted by the data contract. Never use y in fitting.
    """
    maps = {
        column: {value: index for index, value in enumerate(
            sorted(train[column].astype(str).unique()), start=1)}
        for column in CATEGORICAL
    }
    mean = train[NUMERIC].mean().to_numpy(dtype=np.float64)
    scale = train[NUMERIC].std(ddof=0).to_numpy(dtype=np.float64)
    scale[scale == 0] = 1

    def transform(frame):
        categories = np.column_stack([
            frame[column].astype(str).map(maps[column]).fillna(0).to_numpy(dtype=np.int64)
            for column in CATEGORICAL
        ])
        numbers = (frame[NUMERIC].to_numpy(dtype=np.float64) - mean) / scale
        return {
            "cat": torch.tensor(categories, dtype=torch.int64),
            "num": torch.tensor(numbers, dtype=torch.float32),
            "y": torch.tensor(frame["returned"].to_numpy(), dtype=torch.float32),
        }

    state = {
        "maps": maps,
        "mean": mean,
        "scale": scale,
        "cardinalities": [len(maps[column]) + 1 for column in CATEGORICAL],
    }
    return transform(train), transform(other), state


class ReturnMLP(nn.Module):
    def __init__(self, cardinalities, n_numeric, emb_dim):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(size, emb_dim, padding_idx=0) for size in cardinalities
        ])
        self.hidden1 = nn.Linear(len(cardinalities) * emb_dim + n_numeric, 64)
        self.dropout = nn.Dropout(0.15)
        self.hidden2 = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, cat, num):
        embedded = [layer(cat[:, index]) for index, layer in enumerate(self.embeddings)]
        x = torch.cat([*embedded, num], dim=1)
        x = self.dropout(torch.relu(self.hidden1(x)))
        x = torch.relu(self.hidden2(x))
        return self.output(x).squeeze(-1)


def build_model(cardinalities, n_numeric, emb_dim):
    """Return nn.Module: model(cat: int64 [n,2], num: float32 [n,5]) -> logits [n].

    Concatenate trainable nn.Embedding(K+1, emb_dim, padding_idx=0) per category
    with numeric inputs (already standardized by encode). MLP: Linear(input,64),
    ReLU, Dropout(.15), Linear(64,32), ReLU, .output=Linear(32,1). Squeeze only
    the last dimension. Initialize .output weight and bias to zero. No sigmoid:
    initialize_bias sets train prevalence; BCEWithLogitsLoss consumes logits.
    """
    return ReturnMLP(cardinalities, n_numeric, emb_dim)


def initialize_bias(model, y):
    """Initialize a constant prediction from TRAIN prevalence, never from valid."""
    p = y.mean().clamp(1e-6, 1 - 1e-6)
    with torch.no_grad():
        model.output.bias.copy_(torch.logit(p).reshape(1))


def lr_at(step, total, warmup, base_lr):
    """Linear warmup: base_lr*step/warmup for step<warmup.

    Then base_lr*(1+cos(pi*(step-warmup)/(total-warmup)))/2.
    Require total>0, 0<=step<=total, 0<=warmup<total; else ValueError.
    warmup=0 starts at base_lr. At step=total return zero.
    """
    if total <= 0 or not 0 <= step <= total or not 0 <= warmup < total:
        raise ValueError("Invalid schedule bounds")
    if step < warmup:
        return base_lr * step / warmup
    return base_lr * (1 + math.cos(math.pi * (step - warmup) / (total - warmup))) / 2


def validation_loss(model, batch):
    model.eval()
    with torch.no_grad():
        return nn.functional.binary_cross_entropy_with_logits(
            model(batch["cat"], batch["num"]), batch["y"]).item()


def overfit_batch(model, batch):
    """Overfit exactly 64 rows, AdamW lr=.03, decay=0, <=600 steps, loss<.03.

    Disable dropout with eval(): autograd still works. Return final BCE loss.
    This mutates the model and must use a fresh model, not a production checkpoint.
    """
    if len(batch["y"]) != 64:
        raise ValueError("overfit_batch expects exactly 64 rows")
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0)
    for _ in range(600):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(batch["cat"], batch["num"]), batch["y"])
        if loss.item() < 0.03:
            break
        loss.backward()
        optimizer.step()
    return validation_loss(model, batch)


def _signature(config, data):
    settings = asdict(config)
    settings.pop("stop_after")
    digest = hashlib.sha256()
    digest.update(repr(settings).encode())
    # test is deliberately absent: it cannot affect fitting or resume.
    for name in ("train", "valid"):
        digest.update(data[name].to_csv(index=False).encode())
    return digest.hexdigest()


def train(config, data, checkpoint_dir=None, resume=False):
    """Train AdamW with BCEWithLogitsLoss and global-step schedule, on CPU.

    total=epochs*ceil(n_train/batch_size), unchanged after an interruption.
    stop_after is an absolute step cap, NOT a new training horizon.
    Validate at full epoch ends; min_delta controls patience, strict minimum
    controls best_state. Return dict: model (BEST weights), last_state, step,
    best_epoch (1-based), best_loss, history, stopped, encoder, train_seconds.
    latest.pt stores continuation weights/optimizer, RNGs, current permutation
    and cursor, encoder, best_state, history, patience counters, signature.
    Save only at return, before loading BEST weights into the returned model.
    Resume requires identical config (except stop_after), train and valid.
    """
    started = perf_counter()
    signature = _signature(config, data)
    seed_everything(config.seed)
    training, valid, encoder = encode(data["train"], data["valid"])
    model = build_model(encoder["cardinalities"], len(NUMERIC), config.emb_dim)
    initialize_bias(model, training["y"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.base_lr,
                                  weight_decay=config.weight_decay)

    n = len(training["y"])
    batches_per_epoch = math.ceil(n / config.batch_size)
    total = config.epochs * batches_per_epoch
    cap = min(total, config.stop_after if config.stop_after is not None else total)
    step = 0
    permutation = None
    cursor = 0
    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    bad_epochs = 0
    stopped = False

    if resume:
        if checkpoint_dir is None:
            raise ValueError("resume requires a checkpoint directory")
        saved = torch.load(Path(checkpoint_dir) / "latest.pt", weights_only=False)
        if saved["signature"] != signature:
            raise ValueError("Config or data changed since checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        permutation = saved["permutation"]
        cursor = saved["cursor"]
        history = saved["history"]
        best_loss = saved["best_loss"]
        best_epoch = saved["best_epoch"]
        best_state = saved["best_state"]
        bad_epochs = saved["bad_epochs"]
        stopped = saved["stopped"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])

    while step < cap and not stopped:
        if permutation is None:
            permutation = torch.randperm(n)
            cursor = 0
        indices = permutation[cursor:cursor + config.batch_size]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step + 1, total, config.warmup, config.base_lr)
        logits = model(training["cat"][indices], training["num"][indices])
        loss = nn.functional.binary_cross_entropy_with_logits(logits, training["y"][indices])
        loss.backward()
        optimizer.step()
        cursor += len(indices)
        step += 1

        if cursor == n:
            current_loss = validation_loss(model, valid)
            history.append(current_loss)
            previous_best = best_loss
            if current_loss < best_loss:
                best_loss = current_loss
                best_epoch = len(history)
                best_state = deepcopy(model.state_dict())
            if current_loss < previous_best - config.min_delta:
                bad_epochs = 0
            else:
                bad_epochs += 1
            stopped = bad_epochs >= config.patience
            permutation = None
            cursor = 0

    last_state = deepcopy(model.state_dict())
    if checkpoint_dir is not None:
        directory = Path(checkpoint_dir)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": last_state,
            "optimizer": optimizer.state_dict(),
            "step": step,
            "permutation": permutation,
            "cursor": cursor,
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
            "encoder": encoder,
            "best_state": best_state,
            "best_loss": best_loss,
            "best_epoch": best_epoch,
            "history": history,
            "bad_epochs": bad_epochs,
            "stopped": stopped,
            "signature": signature,
        }, directory / "latest.pt")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "last_state": last_state,
        "step": step,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "history": history,
        "stopped": stopped,
        "encoder": encoder,
        "train_seconds": perf_counter() - started,
    }


def compare_with_gbdt(data):
    """Fixed protocol: same 5 numeric + 2 categorical features, train-only encoder.

    MLP Config defaults. LightGBM: <=200 trees, 15 leaves, lr=.05, child>=40,
    lambda_l2=1, seed=2026, n_jobs=1; early_stopping(20) by valid log loss.
    Pass category indices explicitly as categorical_feature, not ordinal numbers.
    Report TEST PR AUC (average precision), log loss, train_seconds, best_epoch
    (MLP) / best_iteration (GBDT), in a DataFrame. Timing includes preprocessing
    and validation/early stopping, excludes CSV reading and test inference.
    No model selection or tuning on test. No checkpoint files are produced.
    """
    mlp_start = perf_counter()
    fitted = train(Config(), data)
    mlp_seconds = perf_counter() - mlp_start
    _, mlp_test, _ = encode(data["train"], data["test"])
    fitted["model"].eval()
    with torch.no_grad():
        mlp_probability = fitted["model"](
            mlp_test["cat"], mlp_test["num"]).sigmoid().numpy()

    boost_start = perf_counter()
    train_tensors, valid_tensors, _ = encode(data["train"], data["valid"])

    def frame(tensors):
        values = torch.cat([tensors["cat"], tensors["num"]], dim=1).numpy()
        return pd.DataFrame(values, columns=CATEGORICAL + NUMERIC).astype(
            {name: "int32" for name in CATEGORICAL})

    x_train, x_valid = map(frame, (train_tensors, valid_tensors))
    boost = lgb.LGBMClassifier(
        n_estimators=200, num_leaves=15, learning_rate=0.05,
        min_child_samples=40, reg_lambda=1, random_state=2026,
        n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
    boost.fit(
        x_train, data["train"]["returned"].to_numpy(),
        eval_X=x_valid, eval_y=data["valid"]["returned"].to_numpy(),
        categorical_feature=CATEGORICAL, eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(20, verbose=False)])
    boost_seconds = perf_counter() - boost_start
    _, test_tensors, _ = encode(data["train"], data["test"])
    x_test = frame(test_tensors)
    boost_probability = boost.predict_proba(x_test)[:, 1]

    y_test = data["test"]["returned"].to_numpy()
    return pd.DataFrame([
        {
            "model": "MLP",
            "pr_auc": average_precision_score(y_test, mlp_probability),
            "log_loss": log_loss(y_test, mlp_probability),
            "train_seconds": mlp_seconds,
            "best_epoch": fitted["best_epoch"],
            "last_epoch": len(fitted["history"]),
            "best_iteration": np.nan,
            "last_iteration": np.nan,
        },
        {
            "model": "LightGBM",
            "pr_auc": average_precision_score(y_test, boost_probability),
            "log_loss": log_loss(y_test, boost_probability),
            "train_seconds": boost_seconds,
            "best_epoch": np.nan,
            "last_epoch": np.nan,
            "best_iteration": boost.best_iteration_,
            "last_iteration": boost.booster_.current_iteration(),
        },
    ])


if __name__ == "__main__":
    table = compare_with_gbdt(load_data())
    (LAB / "reports").mkdir(exist_ok=True)
    table.to_csv(LAB / "reports" / "results.csv", index=False)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
