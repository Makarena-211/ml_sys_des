"""Одна батарея тестов для студента и эталона."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import importlib
from pathlib import Path
import sys
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMPL = os.environ.get("LAB_IMPL", "src")
if IMPL not in {"src", "reference"}:
    raise ValueError("LAB_IMPL must be src or reference")


@pytest.fixture(scope="session")
def implementation():
    return {name: importlib.import_module(f"{IMPL}.{name}") for name in ("features", "train", "service")}


@pytest.fixture(scope="session")
def frames():
    return tuple(pd.read_csv(ROOT / "data" / f"{name}.csv") for name in ("train", "parity"))


@pytest.fixture(scope="session")
def artifact(tmp_path_factory, implementation):
    path = tmp_path_factory.mktemp("artifact")
    model = implementation["train"].train_artifact(path)
    return path, model


@pytest.fixture
def setup_app(tmp_path, implementation, artifact, frames):
    from src.contracts import Settings
    from src.store import MemoryFeatureStore
    parity = frames[1]

    def build(*, store=None, artifact_dir=None, timeout=0.020):
        if store is None:
            store = MemoryFeatureStore(dict(zip(parity.store_key, map(int, parity.recent_orders_1h))))
        settings = Settings(artifact_dir=artifact_dir or artifact[0],
                            log_path=tmp_path / "predictions.jsonl", feature_timeout_s=timeout)
        return implementation["service"].create_app(settings, store), store, settings
    return build


@pytest.fixture
def payload(frames):
    row = frames[1].iloc[0].to_dict()
    return {key: row[key] for key in ("store_key", "amount_rub", "account_age_days", "prior_orders")}
