import importlib
import os
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def retrieval():
    # LAB_IMPL=reference runs the same tests against the reference solution.
    sys.path.insert(0, str(LAB / os.environ.get("LAB_IMPL", "src")))
    return importlib.import_module("retrieval")


@pytest.fixture(scope="session")
def data_dir():
    return LAB / "data"
