import importlib.util
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

import pytest
from src.common import baseline, load_data, setup


@pytest.fixture(scope="session")
def impl():
    name = os.environ.get("LAB_IMPL", "src")
    if name not in {"src", "reference"}:
        raise ValueError("LAB_IMPL must be src or reference")
    spec = importlib.util.spec_from_file_location("lab_optimize", LAB / name / "optimize.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session", autouse=True)
def cpu():
    setup()


@pytest.fixture(scope="session")
def data():
    return load_data()


@pytest.fixture(scope="session")
def trained(data):
    setup()
    return baseline(data["train"])
