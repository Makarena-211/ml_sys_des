import importlib.util
import json
import os
from pathlib import Path
import sys

import pandas as pd
import pytest

LAB = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def impl():
    name = os.environ.get("LAB_IMPL", "src")
    if name not in {"src", "reference"}:
        raise ValueError("LAB_IMPL must be src or reference")
    return load(LAB / name / "monitor.py", "lab_monitor")


@pytest.fixture(scope="session")
def config():
    return json.loads((LAB / "config.json").read_text())


@pytest.fixture(scope="session")
def data():
    return {name: pd.read_csv(LAB / "data" / f"{name}.csv")
            for name in ("reference", "batches", "predictions", "labels")}


@pytest.fixture(scope="session")
def generator():
    return load(LAB / "data/make_data.py", "lab_generator")


@pytest.fixture(scope="session")
def reports(impl, config, data):
    return {name: impl.monitor(batch.drop(columns="scenario"), data["reference"], config)
            for name, batch in data["batches"].groupby("scenario")}
