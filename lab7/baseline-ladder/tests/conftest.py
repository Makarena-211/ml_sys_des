import importlib.util
import os
from pathlib import Path
import sys

import pandas as pd
import pytest

LAB = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def ladder():
    implementation = os.environ.get("LAB_IMPL", "src")
    if implementation not in {"src", "reference"}:
        raise ValueError("LAB_IMPL должен быть src или reference")
    spec = importlib.util.spec_from_file_location("ladder", LAB / implementation / "ladder.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def data():
    return {name: pd.read_csv(LAB / "data" / f"{name}.csv") for name in ("train", "valid", "test")}


@pytest.fixture(scope="session")
def results(ladder, data):
    return {candidate.name: ladder.evaluate(candidate, data["train"], data["valid"])
            for candidate in ladder.make_candidates()}
