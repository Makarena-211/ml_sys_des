"""Один набор тестов для решения студента и эталона."""

import importlib
import os
from pathlib import Path
import sys

import pytest

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))


@pytest.fixture(scope="session")
def training():
    implementation = os.environ.get("LAB_IMPL", "src")
    if implementation not in {"src", "reference"}:
        raise ValueError("LAB_IMPL must be src or reference")
    # Настоящее имя модуля нужно для pickle в multiprocessing.spawn.
    return importlib.import_module(f"{implementation}.ddp_train")


@pytest.fixture(scope="session")
def runs(training):
    even = training.Config(n=1000)
    odd = training.Config(shuffle=True)
    return {"even_config": even, "odd_config": odd,
            "single": training.run(1, even), "double": training.run(2, even),
            "odd": training.run(2, odd),
            "dropped": training.run(2, training.Config(shuffle=True, drop_last=True))}
