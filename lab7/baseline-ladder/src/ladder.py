"""Стартовый код. Реализуй четыре функции с TODO; не импортируй reference.

Запускай pytest из папки лабораторной. Контракты и шаблон отчёта — в README.md.
"""
from dataclasses import dataclass
import pickle
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

NUMERIC = ["amount_rub", "account_age_days", "orders_1h", "distance_km", "device_risk"]
CATEGORICAL = ["payment_method"]
FEATURES = NUMERIC + CATEGORICAL
CAPACITY = 0.015


@dataclass
class Candidate:
    name: str
    complexity: int
    model: object


class OrderRule(ClassifierMixin, BaseEstimator):
    """Готовое правило: orders_1h >= 3 И distance_km >= 450."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        score = ((X["orders_1h"] >= 3) & (X["distance_km"] >= 450)).to_numpy(float)
        return np.column_stack([1 - score, score])


def recall_at_capacity(y, scores, order_ids):
    """Готовый помощник: top floor(0.015*n); равенства — по order_id."""
    y, scores = np.asarray(y), np.asarray(scores)
    if y.sum() == 0:
        return float("nan")
    k = int(np.floor(CAPACITY * len(y)))
    ranked = np.lexsort((np.asarray(order_ids).astype(str), -scores))
    return float(y[ranked[:k]].sum() / y.sum())


def make_candidates():
    """Верни list[Candidate] из пяти НЕОБУЧЕННЫХ независимых кандидатов.

    name/complexity: constant/0, rule/1, logistic/2, hgb/3, hgb_weighted/4.
    constant: DummyClassifier(strategy='prior'); rule: готовый OrderRule.
    logistic: Pipeline prep/clf; prep — ColumnTransformer, num — StandardScaler,
    cat — OneHotEncoder(handle_unknown='ignore', sparse_output=False).
    clf — LogisticRegression(C=1.0, max_iter=1000, random_state=2026).
    Оба hgb — Pipeline prep/clf; num — passthrough, cat — такой же one-hot.
    HistGradientBoostingClassifier: max_iter=120, max_leaf_nodes=15,
    min_samples_leaf=40, l2_regularization=2.0, early_stopping=False,
    random_state=2026; class_weight=None или 'balanced' соответственно.
    Признаки только FEATURES; account_group — только для диагностики.
    """
    def make_prep(standardize):
        return ColumnTransformer(
            [("num", StandardScaler() if standardize else "passthrough", NUMERIC),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)]
        )

    def make_hgb(weight):
        return Pipeline([("prep", make_prep(False)), ("clf", HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=2.0, early_stopping=False, random_state=2026,
            class_weight=weight))])

    logistic = Pipeline([
        ("prep", make_prep(True)),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=2026)),
    ])
    return [
        Candidate("constant", 0, DummyClassifier(strategy="prior")),
        Candidate("rule", 1, OrderRule()),
        Candidate("logistic", 2, logistic),
        Candidate("hgb", 3, make_hgb(None)),
        Candidate("hgb_weighted", 4, make_hgb("balanced")),
    ]


def evaluate(candidate, train, valid):
    """Верни dict с ключами name, complexity, pr_auc, recall_at_capacity,
    latency_ms, model_bytes, model (обученный КЛОН candidate.model).

    train/valid — DataFrame по контракту данных; пустая таблица -> ValueError.
    Обучай все преобразования и классификатор только на train[FEATURES].
    pr_auc — average_precision_score(valid.fraud, score), НЕ трапеции.
    recall_at_capacity — готовый помощник; score — predict_proba[:, 1].
    Пакет ровно 1000 строк: valid[FEATURES].iloc[np.arange(1000) % len(valid)].
    После отдельного predict_proba(batch) для прогрева измерь ещё 5 вызовов,
    latency_ms — медиана времени в миллисекундах; подготовку batch не включай.
    model_bytes — len(pickle.dumps(model, protocol=5)), весь fitted pipeline.
    Для сравнимости с эталоном выполняй fit и predict в
    with threadpool_limits(limits=1). Не меняй candidate, train, valid.
    """
    if len(train) == 0 or len(valid) == 0:
        raise ValueError("train и valid должны быть непустыми")
    model = clone(candidate.model)
    with threadpool_limits(limits=1):
        model.fit(train[FEATURES], train["fraud"])
        valid_scores = model.predict_proba(valid[FEATURES])[:, 1]
        batch = valid[FEATURES].iloc[np.arange(1000) % len(valid)]
        model.predict_proba(batch)
        timings = []
        for _ in range(5):
            start = perf_counter()
            model.predict_proba(batch)
            timings.append((perf_counter() - start) * 1000)
    return {
        "name": candidate.name,
        "complexity": candidate.complexity,
        "pr_auc": float(average_precision_score(valid["fraud"], valid_scores)),
        "recall_at_capacity": recall_at_capacity(valid["fraud"], valid_scores, valid["order_id"]),
        "latency_ms": float(np.median(timings)),
        "model_bytes": len(pickle.dumps(model, protocol=5)),
        "model": model,
    }


def choose(results, max_latency_ms):
    """Верни name самой простой подходящей модели из list[dict] evaluate.

    Лучшая PR AUC определяется среди ВСЕХ results. Подходят PR AUC >= best-0.01
    (включая границу с погрешностью 1e-12) И latency_ms <= max_latency_ms.
    Минимизируй (complexity, name); порядок строк результата не влияет.
    Пустые results, неположительный/неконечный бюджет или отсутствие кандидата
    -> ValueError с понятным сообщением. Не пересчитывай best после фильтра.
    """
    if not results:
        raise ValueError("Нет результатов")
    if not np.isfinite(max_latency_ms) or max_latency_ms <= 0:
        raise ValueError("Бюджет задержки должен быть положительным и конечным")
    scores = [row["pr_auc"] for row in results if np.isfinite(row["pr_auc"])]
    if not scores:
        raise ValueError("Нет результатов с конечной PR AUC")
    best = max(scores)
    eligible = [row for row in results
                if np.isfinite(row["pr_auc"])
                and row["pr_auc"] >= best - 0.01 - 1e-12
                and np.isfinite(row["latency_ms"])
                and row["latency_ms"] <= max_latency_ms]
    if not eligible:
        raise ValueError("Нет модели, проходящей качество и бюджет задержки")
    return min(eligible, key=lambda row: (row["complexity"], row["name"]))["name"]


def slice_report(model, valid):
    """Без переобучения верни (table: DataFrame, worst_slice: str | None).

    Строки — все присутствующие account_group, payment_method и их пересечения.
    Колонки: slice, kind, n, n_positive, selected, pr_auc, recall_at_capacity.
    Имена: 'account_group=new', 'payment_method=card',
    'account_group=new & payment_method=card'; kind: marginal / intersection.
    В каждом срезе локальный top floor(0.015*n), одинаковые scores — по order_id.
    Если positives=0, обе метрики NaN. Таблица должна содержать и такие срезы.
    Худший — минимальный (pr_auc, slice) среди intersection с n>=200,
    n_positive>=5; если таких нет, None. Считай predict_proba под
    threadpool_limits(limits=1). Сохрани порядок строк входа и сам valid.
    """
    if len(valid) == 0:
        raise ValueError("valid должна быть непустой")
    with threadpool_limits(limits=1):
        scores = model.predict_proba(valid[FEATURES])[:, 1]

    groups = []
    account_values = valid["account_group"].drop_duplicates().tolist()
    payment_values = valid["payment_method"].drop_duplicates().tolist()
    for value in account_values:
        groups.append((f"account_group={value}", "marginal", valid["account_group"] == value))
    for value in payment_values:
        groups.append((f"payment_method={value}", "marginal", valid["payment_method"] == value))
    for account in account_values:
        for payment in payment_values:
            groups.append((f"account_group={account} & payment_method={payment}", "intersection",
                           (valid["account_group"] == account) & (valid["payment_method"] == payment)))

    rows = []
    for name, kind, mask in groups:
        positions = np.flatnonzero(mask.to_numpy())
        subset = valid.iloc[positions]
        y = subset["fraud"].to_numpy()
        positive_count = int(y.sum())
        if positive_count:
            ap = float(average_precision_score(y, scores[positions]))
            recall = recall_at_capacity(y, scores[positions], subset["order_id"])
        else:
            ap = float("nan")
            recall = float("nan")
        rows.append({"slice": name, "kind": kind, "n": len(subset),
                     "n_positive": positive_count,
                     "selected": int(np.floor(CAPACITY * len(subset))),
                     "pr_auc": ap, "recall_at_capacity": recall})
    columns = ["slice", "kind", "n", "n_positive", "selected", "pr_auc", "recall_at_capacity"]
    table = pd.DataFrame(rows, columns=columns)
    eligible = table[(table["kind"] == "intersection") & (table["n"] >= 200) & (table["n_positive"] >= 5)]
    if eligible.empty:
        return table, None
    worst_row = min(eligible.itertuples(index=False), key=lambda row: (row.pr_auc, row.slice))
    return table, worst_row.slice
