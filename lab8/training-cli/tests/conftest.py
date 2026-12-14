import importlib
import importlib.util
import os
from pathlib import Path
import sys

import pytest
import yaml


LAB = Path(__file__).resolve().parents[1]
IMPL = os.environ.get("LAB_IMPL", "src")
if IMPL not in {"src", "reference"}:
    raise ValueError("LAB_IMPL: выбери src или reference")
sys.path.insert(0, str(LAB / IMPL))


@pytest.fixture(scope="session")
def trainer():
    return importlib.import_module("trainer.core")


@pytest.fixture(scope="session")
def generator():
    spec = importlib.util.spec_from_file_location("make_data", LAB / "data/make_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_data


@pytest.fixture
def config(tmp_path, generator):
    (tmp_path / "configs").mkdir()
    generator(tmp_path / "data/reviews.csv", n=600)
    path = tmp_path / "configs/base.yaml"
    path.write_text(yaml.safe_dump({
        "data": {"path": "../data/reviews.csv"},
        "output_dir": "../runs",
    }), encoding="utf-8")
    return path


@pytest.fixture
def cli_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(LAB / IMPL)
    return env
