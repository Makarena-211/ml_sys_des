import importlib.util
import os
from pathlib import Path
import sys

import pytest

sys.dont_write_bytecode = True
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))


@pytest.fixture(scope="session")
def impl():
    name = os.environ.get("LAB_IMPL", "src")
    if name not in {"src", "reference"}:
        raise ValueError("LAB_IMPL must be src or reference")
    spec = importlib.util.spec_from_file_location("lab_rollout", LAB / name / "rollout.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def generator():
    from data.make_data import make_stream
    return make_stream
