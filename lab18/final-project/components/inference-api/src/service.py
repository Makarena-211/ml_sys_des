"""HTTP-сервис антифрода с явными режимами деградации."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
import numpy as np
import pandas as pd
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from src.contracts import FEATURE_NAMES, ROOT, Order, Prediction, Settings
from src.features import prepare_features
from src.store import MemoryFeatureStore


@dataclass(frozen=True)
class Bundle:
    model_version: str
    threshold: float
    coef: np.ndarray
    intercept: float

    def predict_proba(self, X):
        z = np.asarray(X, dtype=np.float64) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))


def load_bundle(artifact_dir):
    """Прочитать model.json и manifest.json, проверить числа и порядок признаков.

    Вернуть объект: model_version, threshold, predict_proba(X) -> [n] вероятностей.
    Недоступные/повреждённые файлы: OSError/ValueError, не общий except Exception.
    Не загружать артефакт внутри /predict. Не использовать pickle.
    """
    root = Path(artifact_dir)
    model = json.loads((root / "model.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("feature order differs from service")
    version = manifest.get("model_version")
    threshold = manifest.get("threshold")
    coef = model.get("coef")
    intercept = model.get("intercept")
    if not isinstance(version, str) or not version:
        raise ValueError("invalid model version")
    if not isinstance(threshold, (float, int)) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("invalid threshold")
    if not isinstance(coef, list) or len(coef) != len(FEATURE_NAMES):
        raise ValueError("invalid coefficient count")
    if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in coef):
        raise ValueError("invalid coefficients")
    if not isinstance(intercept, (int, float)) or not np.isfinite(intercept):
        raise ValueError("invalid intercept")
    return Bundle(version, float(threshold), np.asarray(coef, dtype=np.float64), float(intercept))


async def fetch_online(store, key, timeout_s):
    """Вернуть (recent_orders_1h, reasons), ограничив await store.get(key).

    Тайм-аут -> (0, ['feature_timeout']), ConnectionError -> feature_unavailable,
    None -> feature_missing, успех -> (value, []). Отмена должна дойти до store.
    """
    try:
        value = await asyncio.wait_for(store.get(key), timeout=timeout_s)
    except asyncio.TimeoutError:
        return 0, ["feature_timeout"]
    except ConnectionError:
        return 0, ["feature_unavailable"]
    if value is None:
        return 0, ["feature_missing"]
    return value, []


def fallback(order):
    """review при amount_rub >= 20000 и account_age_days < 7, иначе approve."""
    return "review" if order.amount_rub >= 20000 and order.account_age_days < 7 else "approve"


def append_log(path, prediction, lock):
    """Дополнить JSONL одной строкой Prediction под lock; не писать входной Order.

    Ошибка записи должна выйти наружу; create_app вернёт 503.
    """
    path = Path(path)
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(prediction.model_dump_json() + "\n")


def create_app(settings=None, store=None):
    """Вернуть FastAPI с lifespan, /predict, /health/live, /health/ready, /metrics.

    Настройки: Settings(); store по умолчанию MemoryFeatureStore.from_json(data/online_features.json).
    До lifespan started=False, bundle=None; /predict=503, live=200, ready=503.
    lifespan вызывает load_bundle ровно раз; ошибки чтения -> bundle=None.
    ready=200 только при started и bundle; после shutdown снова ready=503.
    started и bundle доступны в app.state для fault injection в тестах.

    /predict принимает Order; невалидное тело -> 422. Вызывает общий prepare_features.
    Порог берётся из manifest; вероятность >= threshold -> review, иначе approve.
    Если bundle=None, хранилище не вызывается: probability=None, source='rule',
    version='rule-v1', причина model_unavailable. Ответ по схеме Prediction.
    UUID request_id создаётся сервером на каждый запрос; served_at в UTC.
    latency_ms до записи JSONL, histogram включает запись; оба без HTTP-сериализации.

    CollectorRegistry отдельный для app. Histogram antifraud_predict_seconds,
    Counter antifraud_decisions_total{decision,source},
    Counter antifraud_degradations_total{reason}. Метрики только успешных решений.
    /metrics отдаёт generate_latest(registry) с Prometheus content type.
    Не включать request_id или store_key в labels. JSONL содержит только Prediction.
    При OSError журнала -> 503, успешные счётчики не увеличиваются.
    """
    settings = settings or Settings()
    store = store or MemoryFeatureStore.from_json(ROOT / "data" / "online_features.json")
    registry = CollectorRegistry()
    duration = Histogram("antifraud_predict_seconds", "Handler duration", registry=registry)
    decisions = Counter("antifraud_decisions_total", "Completed decisions", ["decision", "source"], registry=registry)
    degradations = Counter("antifraud_degradations_total", "Degraded decisions", ["reason"], registry=registry)
    log_lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.started = True
        try:
            app.state.bundle = load_bundle(settings.artifact_dir)
        except (OSError, ValueError):
            app.state.bundle = None
        try:
            yield
        finally:
            app.state.bundle = None
            app.state.started = False

    app = FastAPI(lifespan=lifespan)
    app.state.started = False
    app.state.bundle = None

    @app.get("/health/live")
    def live():
        return {"live": True}

    @app.get("/health/ready")
    def ready():
        if not app.state.started or app.state.bundle is None:
            return JSONResponse({"ready": False}, status_code=503)
        return {"ready": True}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/predict", response_model=Prediction)
    async def predict(order: Order):
        if not app.state.started:
            raise HTTPException(503, detail="not started")
        started = perf_counter()
        bundle = app.state.bundle
        if bundle is None:
            probability = None
            decision = fallback(order)
            version, source = "rule-v1", "rule"
            reasons = ["model_unavailable"]
        else:
            recent, reasons = await fetch_online(store, order.store_key, settings.feature_timeout_s)
            frame = pd.DataFrame([{**order.model_dump(), "recent_orders_1h": recent}])
            probability = float(bundle.predict_proba(prepare_features(frame))[0])
            decision = "review" if probability >= bundle.threshold else "approve"
            version, source = bundle.model_version, "model"
        result = Prediction(request_id=str(uuid4()), model_version=version,
                            probability=probability, decision=decision, source=source,
                            degraded=bool(reasons), degradation_reasons=reasons,
                            latency_ms=(perf_counter() - started) * 1000,
                            served_at=datetime.now(timezone.utc).isoformat())
        try:
            append_log(settings.log_path, result, log_lock)
        except OSError as exc:
            raise HTTPException(503, detail="decision log unavailable") from exc
        duration.observe(perf_counter() - started)
        decisions.labels(decision=decision, source=source).inc()
        for reason in reasons:
            degradations.labels(reason=reason).inc()
        return result

    return app
