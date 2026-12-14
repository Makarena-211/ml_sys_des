"""Обучение текстовой модели и запись воспроизводимых запусков."""

from datetime import datetime, timezone
from io import BytesIO
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import yaml


DEFAULTS = {
    "data": {"path": "../data/reviews.csv", "target": "label", "test_size": 0.25},
    "model": {"name": "logistic_regression", "C": 1.0, "max_iter": 300},
    "seed": 2026,
    "output_dir": "../runs",
}


class UniqueKeysLoader(yaml.SafeLoader):
    """Запрещает повторные ключи, в том числе внутри секций."""

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"config: повторный ключ {key}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _merge(raw, defaults, prefix=""):
    if not isinstance(raw, dict):
        raise ValueError(f"{prefix or 'config'}: ожидается словарь")
    for key in raw:
        if key not in defaults:
            raise ValueError(f"{prefix + '.' if prefix else ''}{key}: неизвестное поле")
    result = {}
    for key, default in defaults.items():
        name = f"{prefix}.{key}" if prefix else key
        value = raw.get(key, default)
        result[key] = _merge(value, default, name) if isinstance(default, dict) else value
    return result


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: ожидается непустая строка")
    return value


def _number(value, name, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: ожидается число")
    number = float(value)
    if not math.isfinite(number) or number <= 0 or (maximum is not None and number >= maximum):
        raise ValueError(f"{name}: ожидается число в допустимом диапазоне")
    return number


def load_config(path):
    """Прочитать YAML, заполнить defaults и проверить все поля."""
    path = Path(path).resolve()
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeysLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"config: неверный YAML: {exc}") from exc
    config = _merge(raw if raw is not None else {}, DEFAULTS)
    data, model = config["data"], config["model"]
    data["path"] = str((path.parent / _text(data["path"], "data.path")).resolve())
    if type(data["target"]) is not str or data["target"] != "label":
        raise ValueError("data.target: поддерживается только label")
    data["test_size"] = _number(data["test_size"], "data.test_size", maximum=1)
    if type(model["name"]) is not str or model["name"] != "logistic_regression":
        raise ValueError("model.name: поддерживается только logistic_regression")
    model["C"] = _number(model["C"], "model.C")
    if type(model["max_iter"]) is not int or model["max_iter"] <= 0:
        raise ValueError("model.max_iter: ожидается положительное целое число")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed: ожидается целое число от 0 до 2**32 - 1")
    config["output_dir"] = str((path.parent / _text(config["output_dir"], "output_dir")).resolve())
    return config


def set_seed(seed):
    """Установить генераторы Python и NumPy в одинаковое состояние."""
    random.seed(seed)
    np.random.seed(seed)


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_manifest(run_dir, config, data_sha256, config_sha256,
                   started_at, duration_s):
    """Записать происхождение данных, конфигурации и окружения."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"],
                                cwd=Path(__file__).resolve().parent,
                                capture_output=True, text=True, check=False)
        commit = result.stdout.strip() if getattr(result, "returncode", 0) == 0 else None
        if commit is not None and not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            commit = None
    except (OSError, subprocess.SubprocessError):
        commit = None
    manifest = {
        "run_id": run_dir.name,
        "git_commit": commit,
        "data_sha256": data_sha256,
        "config_sha256": config_sha256,
        "seed": config["seed"],
        "python": platform.python_version(),
        "packages": {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "started_at": started_at,
        "duration_s": float(duration_s),
    }
    _write_json(run_dir / "manifest.json", manifest)
    return manifest


def train(config_path, run_id=None):
    """Обучить модель и сохранить четыре файла запуска."""
    config = load_config(config_path)
    if run_id is not None and (not isinstance(run_id, str) or
                               not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id)):
        raise ValueError("run_id: допустимы буквы, цифры, дефис и подчёркивание")
    started_at = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    data_bytes = Path(config["data"]["path"]).read_bytes()
    data_hash = hashlib.sha256(data_bytes).hexdigest()
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    config_hash = hashlib.sha256(canonical).hexdigest()
    if run_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_id = f"{config_hash[:12]}-{data_hash[:12]}-{stamp}"
    output = Path(config["output_dir"])
    run_dir = output / run_id
    if run_dir.exists():
        raise FileExistsError(f"run_id уже существует: {run_id}")
    frame = pd.read_csv(BytesIO(data_bytes))
    for column in ("review_id", "text", config["data"]["target"]):
        if column not in frame:
            raise ValueError(f"data.{column}: отсутствует столбец")
    if frame["review_id"].isna().any() or frame["review_id"].duplicated().any():
        raise ValueError("data.review_id: идентификаторы должны быть уникальны")
    if frame[["text", config["data"]["target"]]].isna().any().any():
        raise ValueError("data.text/data.label: пропущены значения")
    set_seed(config["seed"])
    x_train, x_valid, y_train, y_valid = train_test_split(
        frame["text"], frame[config["data"]["target"]],
        test_size=config["data"]["test_size"], stratify=frame[config["data"]["target"]],
        random_state=config["seed"])
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(C=config["model"]["C"],
                                          max_iter=config["model"]["max_iter"],
                                          solver="lbfgs", random_state=config["seed"])),
    ])
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_valid)
    predictions = model.classes_[probabilities.argmax(axis=1)]
    metrics = {
        "accuracy": float(accuracy_score(y_valid, predictions)),
        "f1_macro": float(f1_score(y_valid, predictions, average="macro")),
        "log_loss": float(log_loss(y_valid, probabilities, labels=model.classes_)),
    }
    output.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()
    try:
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        _write_json(run_dir / "metrics.json", metrics)
        joblib.dump(model, run_dir / "model.joblib")
        write_manifest(run_dir, config, data_hash, config_hash,
                       started_at, perf_counter() - start)
    except Exception:
        shutil.rmtree(run_dir)
        raise
    return run_dir


def _flatten(config, prefix=""):
    result = {}
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(_flatten(value, name))
        else:
            result[name] = value
    return result


def compare_runs(left, right):
    """Сравнить два сохранённых запуска без изменения их файлов."""
    left, right = Path(left), Path(right)
    left_metrics = json.loads((left / "metrics.json").read_text(encoding="utf-8"))
    right_metrics = json.loads((right / "metrics.json").read_text(encoding="utf-8"))
    left_config = _flatten(yaml.safe_load((left / "config.yaml").read_text(encoding="utf-8")))
    right_config = _flatten(yaml.safe_load((right / "config.yaml").read_text(encoding="utf-8")))
    return {
        "metrics": {name: {"left": value, "right": right_metrics[name],
                           "delta": right_metrics[name] - value}
                    for name, value in left_metrics.items()},
        "config_changes": {name: {"left": value, "right": right_config.get(name)}
                           for name, value in left_config.items()
                           if value != right_config.get(name)},
    }
