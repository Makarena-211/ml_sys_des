from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
import yaml


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def update(path, **changes):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg.update(changes)
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")


def run_cli(env, cwd, *args):
    return subprocess.run([sys.executable, "-m", "trainer", *args], env=env,
                          cwd=cwd, capture_output=True, text=True, timeout=60)


def test_identical_runs(trainer, config):
    a = trainer.train(config, run_id="repeat-a")
    b = trainer.train(config, run_id="repeat-b")
    assert isinstance(a, Path)
    assert read_json(a / "metrics.json") == read_json(b / "metrics.json")
    ma, mb = read_json(a / "manifest.json"), read_json(b / "manifest.json")
    for key in ("data_sha256", "config_sha256", "seed"):
        assert ma[key] == mb[key]
    assert ma["run_id"] != mb["run_id"]
    assert all(v["delta"] == 0 for v in trainer.compare_runs(a, b)["metrics"].values())
    assert trainer.compare_runs(a, b)["config_changes"] == {}


def test_seed_changes_config_hash(trainer, config):
    a = trainer.train(config, "seed-a")
    update(config, seed=2027)
    b = trainer.train(config, "seed-b")
    ma, mb = read_json(a / "manifest.json"), read_json(b / "manifest.json")
    assert ma["data_sha256"] == mb["data_sha256"]
    assert ma["config_sha256"] != mb["config_sha256"]


def test_config_defaults_and_hash_canonicalization(trainer, config):
    a = trainer.train(config, "minimal")
    full = trainer.load_config(config)
    assert full["seed"] == 2026
    assert full["data"]["test_size"] == 0.25
    assert full["model"] == {"name": "logistic_regression", "C": 1.0, "max_iter": 300}
    # Другой порядок ключей, комментарий и C как int не меняют итоговый конфиг.
    full["model"]["C"] = 1
    config.write_text("# same experiment\n" + yaml.safe_dump(full, sort_keys=False), encoding="utf-8")
    b = trainer.train(config, "explicit")
    ma, mb = read_json(a / "manifest.json"), read_json(b / "manifest.json")
    assert ma["config_sha256"] == mb["config_sha256"]
    saved = yaml.safe_load((b / "config.yaml").read_text(encoding="utf-8"))
    canonical = json.dumps(saved, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == mb["config_sha256"]
    assert saved == trainer.load_config(config)


@pytest.mark.parametrize("raw, key", [
    ({"unknown": 4}, "unknown"),
    ({"model": {"depth": 3}}, "model.depth"),
    ({"data": {"split_seed": 1}}, "data.split_seed"),
    ({"seed": "2026"}, "seed"),
    ({"seed": True}, "seed"),
    ({"seed": -1}, "seed"),
    ({"seed": 2**32}, "seed"),
    ({"model": "linear"}, "model"),
    ({"model": {"C": "1.0"}}, "model.C"),
    ({"model": {"C": True}}, "model.C"),
    ({"model": {"C": float("nan")}}, "model.C"),
    ({"model": {"C": float("inf")}}, "model.C"),
    ({"model": {"C": 0}}, "model.C"),
    ({"model": {"max_iter": 1.5}}, "model.max_iter"),
    ({"model": {"max_iter": 0}}, "model.max_iter"),
    ({"model": {"name": "unavailable"}}, "model.name"),
    ({"output_dir": 123}, "output_dir"),
    ({"output_dir": " "}, "output_dir"),
    ({"data": {"test_size": 1}}, "data.test_size"),
    ({"data": {"test_size": False}}, "data.test_size"),
    ({"data": {"target": "text"}}, "data.target"),
    ({"data": {"path": ""}}, "data.path"),
])
def test_invalid_config(trainer, config, raw, key):
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(key)):
        trainer.load_config(config)


@pytest.mark.parametrize("raw, key", [
    ("seed: 1\nseed: 2\n", "seed"),
    ("- seed\n- 2026\n", "config"),
    ("model: [\n", "config"),
    ("!!python/object/apply:builtins.print ['wrong']", "config"),
])
def test_malformed_yaml(trainer, config, raw, key):
    config.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        trainer.load_config(config)


def test_manifest_contract(trainer, config):
    run = trainer.train(config, "manifest-check")
    assert {p.name for p in run.iterdir()} == {
        "config.yaml", "metrics.json", "model.joblib", "manifest.json",
    }
    m = read_json(run / "manifest.json")
    required = {"run_id", "git_commit", "data_sha256", "config_sha256", "seed",
                "python", "packages", "started_at", "duration_s"}
    assert required <= m.keys()
    assert m["run_id"] == run.name
    assert m["git_commit"] is None or re.fullmatch(r"[0-9a-f]{40,64}", m["git_commit"])
    assert type(m["seed"]) is int and m["seed"] == 2026
    assert isinstance(m["python"], str) and re.match(r"\d+\.\d+\.\d+", m["python"])
    for key in ("data_sha256", "config_sha256"):
        assert isinstance(m[key], str) and re.fullmatch(r"[0-9a-f]{64}", m[key])
    assert isinstance(m["packages"], dict)
    assert {"sklearn", "numpy", "pandas"} <= m["packages"].keys()
    assert all(isinstance(x, str) and x for x in m["packages"].values())
    assert isinstance(m["started_at"], str)
    assert datetime.fromisoformat(m["started_at"]).utcoffset().total_seconds() == 0
    assert type(m["duration_s"]) is float and math.isfinite(m["duration_s"]) and m["duration_s"] >= 0
    metrics = read_json(run / "metrics.json")
    assert set(metrics) == {"accuracy", "f1_macro", "log_loss"}
    assert all(type(x) is float and math.isfinite(x) for x in metrics.values())
    assert 0 <= metrics["accuracy"] <= 1 and 0 <= metrics["f1_macro"] <= 1
    assert metrics["log_loss"] >= 0


def test_write_manifest_without_git(trainer, config, tmp_path, monkeypatch):
    cfg = trainer.load_config(config)
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", no_git)
    path = tmp_path / "manual"
    path.mkdir()
    trainer.write_manifest(path, cfg, "a" * 64, "b" * 64,
                           "2026-10-23T10:00:00+00:00", 0.25)
    assert read_json(path / "manifest.json")["git_commit"] is None


def test_write_manifest_git_commit(trainer, config, tmp_path, monkeypatch):
    def git_ok(*args, **kwargs):
        assert "rev-parse" in args[0]
        return SimpleNamespace(stdout="c" * 40 + "\n")
    monkeypatch.setattr(subprocess, "run", git_ok)
    path = tmp_path / "git-case"
    path.mkdir()
    trainer.write_manifest(path, trainer.load_config(config), "a" * 64, "b" * 64,
                           "2026-10-23T10:00:00+00:00", 0.25)
    assert read_json(path / "manifest.json")["git_commit"] == "c" * 40


def test_compare_reports_nested_changes(trainer, config):
    left = trainer.train(config, "left")
    update(config, seed=2027, model={"C": 0.25})
    right = trainer.train(config, "right")
    before = {str(p): p.read_bytes() for run in (left, right) for p in run.iterdir()}
    comparison = trainer.compare_runs(left, right)
    assert comparison["config_changes"] == {
        "seed": {"left": 2026, "right": 2027},
        "model.C": {"left": 1.0, "right": 0.25},
    }
    a, b = read_json(left / "metrics.json"), read_json(right / "metrics.json")
    assert comparison["metrics"] == {
        key: {"left": a[key], "right": b[key], "delta": b[key] - a[key]} for key in a
    }
    assert before == {str(p): p.read_bytes() for run in (left, right) for p in run.iterdir()}


def test_data_hash_uses_bytes(trainer, config):
    a = trainer.train(config, "before-byte")
    data = Path(trainer.load_config(config)["data"]["path"])
    # Добавлен ровно один байт. Пустая строка не меняет таблицу pandas.
    data.write_bytes(data.read_bytes() + b"\n")
    b = trainer.train(config, "after-byte")
    ma, mb = read_json(a / "manifest.json"), read_json(b / "manifest.json")
    assert ma["data_sha256"] != mb["data_sha256"]
    assert mb["data_sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
    assert ma["config_sha256"] == mb["config_sha256"]
    assert read_json(a / "metrics.json") == read_json(b / "metrics.json")
    # Отдельно меняем ровно один существующий байт в ID, сохраняя длину файла.
    before = data.read_bytes()
    after = before.replace(b"r00000", b"s00000", 1)
    assert len(before) == len(after) and sum(x != y for x, y in zip(before, after)) == 1
    data.write_bytes(after)
    c = trainer.train(config, "replaced-byte")
    mc = read_json(c / "manifest.json")
    assert mc["data_sha256"] != mb["data_sha256"]
    assert mc["data_sha256"] == hashlib.sha256(after).hexdigest()
    assert read_json(c / "metrics.json") == read_json(b / "metrics.json")


def test_generator_reproducibility(generator, tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    generator(a, n=600, seed=2026)
    generator(b, n=600, seed=2026)
    assert a.read_bytes() == b.read_bytes()
    generator(b, n=600, seed=2027)
    assert a.read_bytes() != b.read_bytes()


def test_set_seed(trainer):
    trainer.set_seed(2026)
    a = (random.random(), np.random.random())
    trainer.set_seed(2026)
    assert a == (random.random(), np.random.random())
    trainer.set_seed(2027)
    assert a != (random.random(), np.random.random())


def test_saved_pipeline_and_train_only_vocabulary(trainer, config):
    cfg = trainer.load_config(config)
    data = Path(cfg["data"]["path"])
    frame = pd.read_csv(data)
    # Уникальный токен в каждой строке выявит fit на validation.
    frame["text"] += [f" uniquetoken{i}" for i in range(len(frame))]
    frame.to_csv(data, index=False)
    run = trainer.train(config, "pipeline")
    model = joblib.load(run / "model.joblib")
    x_train, x_valid, _, y_valid = train_test_split(frame["text"], frame["label"],
        test_size=cfg["data"]["test_size"], random_state=cfg["seed"], stratify=frame["label"])
    expected = TfidfVectorizer(ngram_range=(1, 2)).fit(x_train)
    assert model.named_steps["tfidf"].vocabulary_ == expected.vocabulary_
    probabilities = model.predict_proba(["кроссовки тесно пальцам"])
    assert probabilities.shape == (1, 3)
    assert np.isclose(probabilities.sum(), 1)
    valid_proba = model.predict_proba(x_valid)
    valid_pred = model.classes_[valid_proba.argmax(axis=1)]
    # Метрики в файле действительно относятся к сохранённой модели и holdout.
    assert read_json(run / "metrics.json") == {
        "accuracy": float(accuracy_score(y_valid, valid_pred)),
        "f1_macro": float(f1_score(y_valid, valid_pred, average="macro")),
        "log_loss": float(log_loss(y_valid, valid_proba, labels=model.classes_)),
    }


def test_paths_independent_of_cwd(trainer, config, tmp_path, monkeypatch):
    expected = trainer.load_config(config)
    monkeypatch.chdir(tmp_path.parent)
    assert trainer.load_config(config) == expected
    assert trainer.train(config, "different-cwd").exists()


def test_existing_run_is_not_overwritten(trainer, config):
    run = trainer.train(config, "keep")
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    with pytest.raises(FileExistsError, match="run_id"):
        trainer.train(config, "keep")
    assert before == {p.name: p.read_bytes() for p in run.iterdir()}


@pytest.mark.parametrize("run_id", ["../escape", "/absolute", "", "space name"])
def test_invalid_run_id(trainer, config, run_id):
    with pytest.raises(ValueError, match="run_id"):
        trainer.train(config, run_id)


def test_automatic_run_id(trainer, config):
    a, b = trainer.train(config), trainer.train(config)
    assert a != b
    manifest = read_json(a / "manifest.json")
    assert a.name.startswith(manifest["config_sha256"][:12] + "-" + manifest["data_sha256"][:12] + "-")


def test_failure_leaves_no_completed_run(trainer, config, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("simulated manifest write failure")
    monkeypatch.setattr(trainer, "write_manifest", fail)
    with pytest.raises(OSError, match="simulated"):
        trainer.train(config, "broken")
    output = Path(trainer.load_config(config)["output_dir"])
    assert not list(output.glob("*"))


@pytest.mark.parametrize("column", ["label", "text", "review_id"])
def test_missing_data_column(trainer, config, column):
    data = Path(trainer.load_config(config)["data"]["path"])
    pd.read_csv(data).drop(columns=[column]).to_csv(data, index=False)
    with pytest.raises(ValueError, match=f"data.{column}"):
        trainer.train(config, "bad-data")


def test_cli_train_compare_and_error(cli_env, config, tmp_path):
    for name in ("cli-a", "cli-b"):
        result = run_cli(cli_env, tmp_path, "train", "--config", str(config), "--run-id", name)
        assert result.returncode == 0, result.stderr
        assert Path(result.stdout.strip()).is_dir()
    output = config.parent.parent / "runs"
    result = run_cli(cli_env, tmp_path, "compare", str(output / "cli-a"), str(output / "cli-b"))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["config_changes"] == {}
    assert all(item["delta"] == 0 for item in report["metrics"].values())
    update(config, model={"max_iter": "wrong"})
    result = run_cli(cli_env, tmp_path, "train", "--config", str(config))
    assert result.returncode == 2
    assert "model.max_iter" in result.stderr and "Traceback" not in result.stderr
