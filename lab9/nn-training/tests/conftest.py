import importlib.util
import os
from pathlib import Path
import sys

import pandas as pd
import pytest

LAB = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


@pytest.fixture(scope="session")
def training():
    implementation = os.environ.get("LAB_IMPL", "src")
    if implementation not in {"src", "reference"}:
        raise ValueError("LAB_IMPL must be src or reference")
    spec = importlib.util.spec_from_file_location("lab_training", LAB / implementation / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def data():
    return {name: pd.read_csv(LAB / "data" / f"{name}.csv")
            for name in ("train", "valid", "test")}


@pytest.fixture
def small_data(data):
    return {name: frame.iloc[:513 if name == "train" else 160].copy()
            for name, frame in data.items()}
