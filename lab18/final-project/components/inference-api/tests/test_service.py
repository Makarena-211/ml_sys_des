from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import time
from uuid import UUID
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from src.contracts import FEATURE_NAMES
from src.store import MemoryFeatureStore


def request_row(row):
    return {key: row[key] for key in ("store_key", "amount_rub", "account_age_days", "prior_orders")}


def samples(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    return [sample for family in text_string_to_metric_families(response.text) for sample in family.samples]


def total(client, name):
    return sum(sample.value for sample in samples(client) if sample.name == name)


def test_generator(frames):
    from data.make_data import make_frames
    for actual, expected, size in zip(frames, make_frames(), (4000, 200)):
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-10, rtol=1e-10)
        assert len(actual) == size and actual.fraud.sum() == size // 200
        assert actual.store_key.is_unique
    assert set(frames[0].store_key).isdisjoint(frames[1].store_key)


def test_features(implementation):
    frame = pd.DataFrame([dict(amount_rub=6000, account_age_days=365, prior_orders=3,
                              recent_orders_1h=2, fraud=1, store_key="k000017")])
    before = frame.copy(deep=True)
    features = implementation["features"].prepare_features(frame)
    np.testing.assert_allclose(features, [[np.log(2), 1, np.log(4), 2]], atol=1e-14)
    assert features.dtype == np.float64
    pd.testing.assert_frame_equal(frame, before)
    assert implementation["features"].prepare_features(frame.iloc[:0]).shape == (0, 4)


def test_artifact_contract(artifact):
    path, model = artifact
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest == dict(model_version="antifraud-2026.1", threshold=0.02,
                            feature_names=list(FEATURE_NAMES), seed=2026)
    weights = json.loads((path / "model.json").read_text())
    np.testing.assert_allclose(weights["coef"], model.coef_[0], atol=1e-14)
    assert weights["intercept"] == model.intercept_[0]


def test_lifecycle_load_once(setup_app, implementation, monkeypatch, payload):
    module = implementation["service"]
    original = module.load_bundle
    calls = []

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(module, "load_bundle", counted)
    app, _, _ = setup_app()
    # Без контекстного менеджера TestClient не запускает lifespan.
    with_lifespan_disabled = TestClient(app)
    assert with_lifespan_disabled.get("/health/live").json() == {"live": True}
    assert with_lifespan_disabled.get("/health/ready").status_code == 503
    assert with_lifespan_disabled.get("/health/ready").json() == {"ready": False}
    assert with_lifespan_disabled.post("/predict", json=payload).status_code == 503
    assert calls == []
    with TestClient(app) as client:
        assert client.get("/health/ready").json() == {"ready": True}
        for _ in range(3):
            result = client.post("/predict", json=payload)
            assert result.status_code == 200
            assert result.json()["model_version"] == "antifraud-2026.1"
        assert len(calls) == 1
    assert with_lifespan_disabled.get("/health/ready").status_code == 503
    with_lifespan_disabled.close()


@pytest.mark.parametrize("change", [
    {"amount_rub": -1}, {"amount_rub": 0}, {"amount_rub": "6000"},
    {"account_age_days": -1}, {"prior_orders": 1.5}, {"prior_orders": True},
    {"store_key": "user@email.invalid"}, {"unexpected": 1},
])
def test_invalid_schema(setup_app, payload, change):
    app, store, _ = setup_app()
    with TestClient(app) as client:
        assert client.post("/predict", json={**payload, **change}).status_code == 422
        assert store.calls == 0
        assert total(client, "antifraud_decisions_total") == 0


def test_missing_field(setup_app, payload):
    app, _, _ = setup_app()
    payload.pop("amount_rub")
    with TestClient(app) as client:
        assert client.post("/predict", json=payload).status_code == 422


def test_nonfinite_schema():
    from pydantic import ValidationError
    from src.contracts import Order
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            Order(store_key="k000017", amount_rub=value, account_age_days=1, prior_orders=0)


def test_parity_200(setup_app, frames, implementation, artifact):
    app, _, _ = setup_app()
    parity = frames[1]
    expected = artifact[1].predict_proba(implementation["features"].prepare_features(parity))[:, 1]
    with TestClient(app) as client:
        responses = [client.post("/predict", json=request_row(row)) for row in parity.to_dict("records")]
    assert all(response.status_code == 200 for response in responses)
    results = [response.json() for response in responses]
    np.testing.assert_allclose([r["probability"] for r in results], expected, rtol=0, atol=1e-12)
    assert [r["decision"] for r in results] == ["review" if p >= 0.02 else "approve" for p in expected]
    assert len({r["request_id"] for r in results}) == 200
    assert all(not r["degraded"] for r in results)


def test_timeout_cancel_and_budget(setup_app, payload, implementation):
    slow = MemoryFeatureStore({payload["store_key"]: 99}, delay_s=0.200)
    app, _, _ = setup_app(store=slow)
    with TestClient(app) as client:
        # Прогреваем обработчик без задержки, затем включаем отказ.
        slow.delay_s = 0
        client.post("/predict", json=payload)
        slow.delay_s = 0.200
        start = time.perf_counter()
        response = client.post("/predict", json=payload)
        elapsed_ms = (time.perf_counter() - start) * 1000
        assert response.status_code == 200
        result = response.json()
        assert result["degraded"] and result["degradation_reasons"] == ["feature_timeout"]
        assert result["source"] == "model"
        assert elapsed_ms < 100, f"timeout request took {elapsed_ms:.1f} ms"
        assert slow.cancelled == 1
        frame = pd.DataFrame([{**payload, "recent_orders_1h": 0}])
        expected = app.state.bundle.predict_proba(implementation["features"].prepare_features(frame))[0]
        assert result["probability"] == pytest.approx(expected, abs=1e-12)
        assert total(client, "antifraud_degradations_total") == 1


@pytest.mark.parametrize("unavailable,reason", [(True, "feature_unavailable"), (False, "feature_missing")])
def test_store_failure(setup_app, payload, unavailable, reason):
    app, _, _ = setup_app(store=MemoryFeatureStore(unavailable=unavailable))
    with TestClient(app) as client:
        result = client.post("/predict", json=payload).json()
        assert result["source"] == "model"
        assert result["degradation_reasons"] == [reason]
        assert result["degraded"]


@pytest.mark.parametrize("amount,age,decision", [(20000, 6, "review"), (19999, 6, "approve"), (20000, 7, "approve")])
def test_missing_model_rule(setup_app, tmp_path, payload, amount, age, decision):
    app, store, _ = setup_app(artifact_dir=tmp_path / "missing")
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        result = client.post("/predict", json={**payload, "amount_rub": amount, "account_age_days": age}).json()
        assert result["decision"] == decision
        assert result["probability"] is None and result["model_version"] == "rule-v1"
        assert result["source"] == "rule" and result["degraded"]
        assert result["degradation_reasons"] == ["model_unavailable"]
        assert store.calls == 0


def test_runtime_model_loss(setup_app, payload):
    app, _, _ = setup_app()
    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 200
        app.state.bundle = None
        assert client.get("/health/ready").status_code == 503
        assert client.post("/predict", json=payload).json()["source"] == "rule"


@pytest.mark.parametrize("damage", ["wrong_order", "nan", "broken_json"])
def test_damaged_artifact(setup_app, artifact, tmp_path, damage):
    path = tmp_path / "damaged"
    path.mkdir()
    for name in ("model.json", "manifest.json"):
        (path / name).write_text((artifact[0] / name).read_text())
    if damage == "wrong_order":
        value = json.loads((path / "manifest.json").read_text())
        value["feature_names"] = list(reversed(FEATURE_NAMES))
        (path / "manifest.json").write_text(json.dumps(value))
    elif damage == "nan":
        (path / "model.json").write_text('{"coef":[NaN,0,0,0],"intercept":0}')
    else:
        (path / "model.json").write_text("{")
    app, _, _ = setup_app(artifact_dir=path)
    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 503


def test_threshold_from_manifest(setup_app, payload, artifact, tmp_path):
    app, _, _ = setup_app()
    with TestClient(app) as client:
        baseline = client.post("/predict", json=payload).json()["probability"]
    changed = tmp_path / "changed-threshold"
    changed.mkdir()
    (changed / "model.json").write_text((artifact[0] / "model.json").read_text())
    manifest = json.loads((artifact[0] / "manifest.json").read_text())
    for threshold, decision in [(baseline, "review"), (min(1, baseline + 0.001), "approve")]:
        manifest["threshold"] = threshold
        (changed / "manifest.json").write_text(json.dumps(manifest))
        app, _, _ = setup_app(artifact_dir=changed)
        with TestClient(app) as client:
            assert client.post("/predict", json=payload).json()["decision"] == decision


def test_metrics_and_log_privacy(setup_app, payload):
    app, _, settings = setup_app()
    with TestClient(app) as client:
        assert total(client, "antifraud_decisions_total") == 0
        results = [client.post("/predict", json=payload).json() for _ in range(2)]
        assert total(client, "antifraud_decisions_total") == 2
        assert total(client, "antifraud_predict_seconds_count") == 2
        assert total(client, "antifraud_degradations_total") == 0
        for sample in samples(client):
            assert not ({"request_id", "store_key"} & set(sample.labels))
    lines = [json.loads(line) for line in settings.log_path.read_text().splitlines()]
    assert lines == results
    assert all(set(line).isdisjoint(payload) for line in lines)
    assert all(UUID(line["request_id"]).version == 4 for line in lines)
    assert all(datetime.fromisoformat(line["served_at"]).utcoffset().total_seconds() == 0 for line in lines)


def test_log_failure_explicit(setup_app, payload):
    app, _, settings = setup_app()
    settings.log_path.mkdir()  # Запись файла в каталог вызовет OSError.
    with TestClient(app) as client:
        assert client.post("/predict", json=payload).status_code == 503
        assert total(client, "antifraud_decisions_total") == 0


def test_concurrent_ids_and_jsonl(setup_app, frames):
    app, _, settings = setup_app()
    requests = [request_row(row) for row in frames[1].iloc[:20].to_dict("records")]
    with TestClient(app) as client:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda value: client.post("/predict", json=value).json(), requests))
        assert total(client, "antifraud_decisions_total") == 20
    assert len({result["request_id"] for result in results}) == 20
    lines = [json.loads(line) for line in settings.log_path.read_text().splitlines()]
    assert {line["request_id"] for line in lines} == {r["request_id"] for r in results}


def test_latency_500(setup_app, payload):
    app, _, _ = setup_app()
    with TestClient(app) as client:
        for _ in range(20):
            assert client.post("/predict", json=payload).status_code == 200
        times = []
        for _ in range(500):
            start = time.perf_counter()
            assert client.post("/predict", json=payload).status_code == 200
            times.append((time.perf_counter() - start) * 1000)
    p95 = np.quantile(times, 0.95)
    assert p95 < 100, f"soft TestClient p95 limit: {p95:.2f} ms >= 100 ms"
