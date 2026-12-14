import importlib.util
import os
from pathlib import Path
import sys

import pandas as pd
import pytest

LAB = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def ev():
    impl = os.environ.get("LAB_IMPL", "src")
    if impl not in {"src", "reference"}:
        raise ValueError("LAB_IMPL must be src or reference")
    return load(LAB / impl / "evaluate.py", "lab_evaluate")


@pytest.fixture(scope="session")
def frame():
    return pd.read_csv(LAB / "data/orders.csv")


@pytest.fixture(scope="session")
def generator():
    return load(LAB / "data/make_data.py", "lab_generator")


@pytest.fixture(scope="session")
def report(ev, frame):
    return {"overall": ev.paired_bootstrap(frame.returned, frame.score_a,
                                          frame.score_b, ev.brier),
            "slices": ev.slice_report(frame, ev.SLICE_COLUMNS, 80),
            "ece_b": ev.calibration(frame.returned, frame.score_b, 10)["ece"]}
