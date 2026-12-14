"""Стартовый код: семь функций с TODO; запуск уже готов."""
import json
import os
import warnings
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


def _numeric(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError("expected a nonempty finite numeric vector")
    return a


def psi(ref, cur, bins=10):
    """Верни float PSI, bins — целое >=2. Внутренние границы:
    unique(quantile(ref, arange(1,bins)/bins)), края -inf/+inf. Граница
    входит в правую корзину. Добавь 0.5 к каждому счётчику, нормируй
    окна отдельно. Сумма (q-p)*log(q/p), натуральный логарифм. Не учи
    границы на cur. Константную внутреннюю границу сохрани. Пустые,
    нечисловые, NaN/inf и многомерные входы: ValueError.
    """
    a, b = _numeric(ref), _numeric(cur)
    if not isinstance(bins, (int, np.integer)) or isinstance(bins, bool) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    edges = np.unique(np.quantile(a, np.arange(1, bins) / bins))
    edges = np.r_[-np.inf, edges, np.inf]
    p = (np.histogram(a, bins=edges)[0].astype(float) + 0.5)
    q = (np.histogram(b, bins=edges)[0].astype(float) + 0.5)
    p /= p.sum()
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def ks_test(ref, cur):
    """Верни dict statistic=D, p_value=p через
    scipy.stats.ks_2samp(method="asymp"). Вход: непустые конечные
    одномерные числовые массивы, иначе ValueError.
    """
    a, b = _numeric(ref), _numeric(cur)
    result = ks_2samp(a, b, method="asymp")
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def chi2_test(ref, cur):
    """Верни dict statistic=chi2, p_value=p, tv=total_variation.
    Общий словарь наблюдаемых категорий обоих окон, включая новые.
    Таблица счётчиков 2 x K; chi2_contingency(correction=False).
    tv=0.5*sum(abs(ref_freq-cur_freq)). Одна категория: 0,1,0.
    Пустые массивы, пропуски, любой ожидаемый счётчик <5: ValueError;
    редкие категории должны быть объединены до вызова теста.
    """
    a, b = np.asarray(ref, dtype=object), np.asarray(cur, dtype=object)
    if a.ndim != 1 or b.ndim != 1 or not len(a) or not len(b):
        raise ValueError("expected nonempty categorical vectors")
    if pd.isna(a).any() or pd.isna(b).any():
        raise ValueError("missing categories are not allowed")
    categories = list(dict.fromkeys([*a.tolist(), *b.tolist()]))
    ai = pd.Series(a).value_counts().reindex(categories, fill_value=0).to_numpy()
    bi = pd.Series(b).value_counts().reindex(categories, fill_value=0).to_numpy()
    table = np.vstack([ai, bi])
    if len(categories) == 1:
        return {"statistic": 0.0, "p_value": 1.0, "tv": 0.0}
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / table.sum()
    if np.any(expected < 5):
        raise ValueError("expected category count below five")
    result = chi2_contingency(table, correction=False)
    p, q = ai / ai.sum(), bi / bi.sum()
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue),
            "tv": float(0.5 * np.abs(p - q).sum())}


def domain_classifier_auc(ref, cur):
    """Верни среднее ROC AUC на трёх отложенных частях.
    Конечные числовые матрицы равной ненулевой ширины, >=30 строк
    каждая, иначе ValueError. Происхождение ref=0, cur=1.
    StratifiedKFold(3, shuffle=True, random_state=2026). Новый
    HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=7,
    min_samples_leaf=20, l2_regularization=1, early_stopping=False,
    random_state=2026) на каждом разбиении. Обучай только на train,
    оцени на valid. Верни среднее трёх AUC, не AUC объединённых оценок.
    day, ID, scenario и бизнес-метки не добавляй. Используй уже
    импортированный threadpool_limits(limits=1) для ограничения потоков.
    """
    a, b = np.asarray(ref, dtype=float), np.asarray(cur, dtype=float)
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] == 0 or a.shape[1] != b.shape[1]
            or min(len(a), len(b)) < 30 or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("invalid domain classifier matrices")
    x = np.concatenate([a, b])
    y = np.r_[np.zeros(len(a), dtype=int), np.ones(len(b), dtype=int)]
    scores = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=2026)
    with threadpool_limits(limits=1):
        for train, valid in cv.split(x, y):
            model = HistGradientBoostingClassifier(
                max_iter=40, max_leaf_nodes=7, min_samples_leaf=20,
                l2_regularization=1, early_stopping=False, random_state=2026)
            model.fit(x[train], y[train])
            scores.append(roc_auc_score(y[valid], model.predict_proba(x[valid])[:, 1]))
    return float(np.mean(scores))


def adjust_pvalues(p_values):
    """Верни ndarray: min(m*p,1) в исходном порядке.
    m считает конечные p текущего дня, NaN сохраняются. PSI/AUC не
    p-значения. inf, значения вне [0,1] и не-вектор: ValueError.
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or np.isinf(p).any() or np.any((p[np.isfinite(p)] < 0) | (p[np.isfinite(p)] > 1)):
        raise ValueError("p-values must be a vector in [0,1] or NaN")
    m = np.isfinite(p).sum()
    out = p.copy()
    if m:
        out[np.isfinite(out)] = np.minimum(1.0, m * out[np.isfinite(out)])
    return out


def monitor(batches, reference, config):
    """Верни dict daily=DataFrame, alerts=DataFrame для одного потока.
    batches: строки заказов с целочисленным day>=1, сортируй дни.
    reference фиксирован; config.json и README описывают параметры.
    Пропуски, нечисловые/inf, contracts.min_std: немедленный data_quality
    даже для малого пакета. Достаточный пакет: KS+PSI для numeric,
    chi2+tv для categorical. Поправка Бонферрони по конечным p дня,
    сломанные признаки исключены. candidate: p_adjusted<alpha И
    PSI>=psi_threshold либо tv>=tv_threshold. Для domain_columns
    отдельно domain_classifier_auc: candidate=AUC>=auc_threshold,
    p_value=p_adjusted=NaN. При поломке входного столбца domain пропусти.
    Счётчик streak отдельный по feature: candidate увеличивает, иначе
    сброс. drift активен при streak>=consecutive_days. Пропущенный
    календарный день или малый пакет разрывает серию. Новый алерт при
    входе в активное состояние/смене kind; после сброса можно повторить.
    Приоритет data_quality выше drift. Входные таблицы не меняй.
    alerts: day,feature,kind (data_quality/drift), даже если строк нет.
    daily: day,feature,n,test,statistic,psi,p_value,p_adjusted,candidate,
    contract_failed,streak,active,status; для категорий также tv.
    status: data_quality/drift/ok/insufficient_data. Имя многомерного
    сигнала domain, test=auc. min_size>=30. Отсутствующий столбец,
    плохие дни, повторы имён, короткий reference, неверный порог
    повторов: ValueError. Полный контракт и ограничения есть в README.
    """
    if not isinstance(batches, pd.DataFrame) or not isinstance(reference, pd.DataFrame):
        raise ValueError("batches and reference must be DataFrames")
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    numeric = list(config.get("numeric", [])); categorical = list(config.get("categorical", []))
    domain_cols = list(config.get("domain_columns", []))
    if len(set(numeric + categorical)) != len(numeric + categorical):
        raise ValueError("feature names must be unique")
    required_batch = set(numeric + categorical + ["day"])
    if not required_batch.issubset(batches.columns) or not set(numeric + categorical).issubset(reference.columns):
        raise ValueError("missing feature columns")
    for name in ("bins", "min_size", "consecutive_days"):
        if not isinstance(config.get(name), (int, np.integer)) or config[name] < (2 if name == "bins" else 1):
            raise ValueError(f"invalid {name}")
    if len(reference) < 1:
        raise ValueError("empty reference")
    alpha = float(config.get("alpha", np.nan)); psi_limit = float(config.get("psi_threshold", np.nan))
    tv_limit = float(config.get("tv_threshold", np.nan)); auc_limit = float(config.get("auc_threshold", np.nan))
    if not (0 < alpha < 1 and psi_limit >= 0 and tv_limit >= 0 and 0 <= auc_limit <= 1):
        raise ValueError("invalid thresholds")
    work = batches.copy(deep=True)
    if work.empty:
        return {"daily": pd.DataFrame(columns=["day", "feature", "n", "test", "statistic", "psi", "p_value", "p_adjusted", "candidate", "contract_failed", "streak", "active", "status"]),
                "alerts": pd.DataFrame(columns=["day", "feature", "kind"])}
    days = pd.to_numeric(work.day, errors="coerce")
    if days.isna().any() or (days < 1).any() or not np.equal(days, np.floor(days)).all():
        raise ValueError("day must be an integer >= 1")
    work["day"] = days.astype(int)
    contract_map = config.get("contracts", {})
    daily_rows, alert_rows = [], []
    streaks = {f: 0 for f in numeric + categorical + ["domain"]}
    active_kind = {f: None for f in streaks}
    previous_day = None
    for day, frame in work.sort_values("day", kind="stable").groupby("day", sort=True):
        n = len(frame)
        if previous_day is not None and day != previous_day + 1:
            streaks = {f: 0 for f in streaks}
        previous_day = int(day)
        metrics = []
        failed = set()
        for feature in numeric:
            raw = frame[feature].to_numpy() if feature in frame else np.array([np.nan])
            vals = pd.to_numeric(pd.Series(raw), errors="coerce").to_numpy(float)
            reason = not np.isfinite(vals).all()
            if not reason and feature in contract_map and "min_std" in contract_map[feature]:
                reason = float(np.std(vals)) < float(contract_map[feature]["min_std"])
            if reason:
                failed.add(feature)
                metrics.append({"day": int(day), "feature": feature, "n": n, "test": "quality", "statistic": np.nan, "psi": np.nan, "p_value": np.nan, "tv": np.nan, "candidate": False, "contract_failed": True})
            elif n < config["min_size"]:
                metrics.append({"day": int(day), "feature": feature, "n": n, "test": "ks", "statistic": np.nan, "psi": np.nan, "p_value": np.nan, "tv": np.nan, "candidate": False, "contract_failed": False})
            else:
                # Сохраняем единый контракт KS; scipy может выдать внутренние
                # предупреждения на константных данных после contract-сигнала.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    k = ks_test(reference[feature], vals)
                effect = psi(reference[feature], vals, config["bins"])
                metrics.append({"day": int(day), "feature": feature, "n": n, "test": "ks", "statistic": k["statistic"], "psi": effect, "p_value": k["p_value"], "tv": np.nan, "candidate": False, "contract_failed": False})
        for feature in categorical:
            vals = frame[feature].to_numpy(dtype=object)
            if pd.isna(vals).any():
                failed.add(feature)
                metrics.append({"day": int(day), "feature": feature, "n": n, "test": "quality", "statistic": np.nan, "psi": np.nan, "p_value": np.nan, "tv": np.nan, "candidate": False, "contract_failed": True})
            elif n < config["min_size"]:
                metrics.append({"day": int(day), "feature": feature, "n": n, "test": "chi2", "statistic": np.nan, "psi": np.nan, "p_value": np.nan, "tv": np.nan, "candidate": False, "contract_failed": False})
            else:
                try:
                    result = chi2_test(reference[feature].to_numpy(), vals)
                    metrics.append({"day": int(day), "feature": feature, "n": n, "test": "chi2", "statistic": result["statistic"], "psi": np.nan, "p_value": result["p_value"], "tv": result["tv"], "candidate": False, "contract_failed": False})
                except ValueError:
                    failed.add(feature)
                    metrics.append({"day": int(day), "feature": feature, "n": n, "test": "chi2", "statistic": np.nan, "psi": np.nan, "p_value": np.nan, "tv": np.nan, "candidate": False, "contract_failed": True})
        domain_invalid = any(c in failed for c in domain_cols)
        if not domain_invalid and n >= config["min_size"] and len(domain_cols) >= 1:
            try:
                auc = domain_classifier_auc(reference[domain_cols].to_numpy(float), frame[domain_cols].to_numpy(float))
            except ValueError:
                auc = np.nan
                domain_invalid = True
            metrics.append({"day": int(day), "feature": "domain", "n": n, "test": "auc", "statistic": auc, "psi": np.nan, "p_value": np.nan, "tv": np.nan, "candidate": bool(np.isfinite(auc) and auc >= auc_limit), "contract_failed": False})
        elif not domain_invalid:
            metrics.append({"day": int(day), "feature": "domain", "n": n, "test": "auc", "statistic": np.nan, "psi": np.nan, "p_value": np.nan, "tv": np.nan, "candidate": False, "contract_failed": False})
        pvals = [m["p_value"] for m in metrics]
        adjusted = adjust_pvalues(pvals)
        for m, pa in zip(metrics, adjusted):
            m["p_adjusted"] = pa
            if m["feature"] in numeric:
                m["candidate"] = bool(not m["contract_failed"] and n >= config["min_size"] and np.isfinite(pa) and pa < alpha and m["psi"] >= psi_limit)
            elif m["feature"] in categorical:
                m["candidate"] = bool(not m["contract_failed"] and n >= config["min_size"] and np.isfinite(pa) and pa < alpha and m["tv"] >= tv_limit)
        for m in metrics:
            f = m["feature"]
            kind = "data_quality" if m["contract_failed"] else ("drift" if m["candidate"] and m["test"] == "auc" or m["candidate"] else None)
            if m["contract_failed"]:
                streaks[f] = 0
            elif m["candidate"]:
                streaks[f] = streaks.get(f, 0) + 1
            else:
                streaks[f] = 0
            active = bool(m["contract_failed"] or streaks[f] >= config["consecutive_days"])
            current_kind = "data_quality" if m["contract_failed"] else ("drift" if active else None)
            if active and active_kind.get(f) != current_kind:
                alert_rows.append({"day": int(day), "feature": f, "kind": current_kind})
            active_kind[f] = current_kind
            m["streak"] = streaks[f]; m["active"] = active
            m["status"] = current_kind or ("insufficient_data" if n < config["min_size"] else "ok")
            daily_rows.append(m)
    daily = pd.DataFrame(daily_rows)
    alerts = pd.DataFrame(alert_rows, columns=["day", "feature", "kind"])
    return {"daily": daily, "alerts": alerts}


def delayed_performance(predictions, labels, maturity_days):
    """Верни dict cohorts=DataFrame,n_ready=int,overall_brier=float.
    predictions: уникальный order_id,predicted_at,score в [0,1],
    единый as_of. labels: уникальный order_id,y в {0,1},available_at.
    Время UTC, maturity_days целое >=0. Соединение слева 1:1.
    Когорта: день прогноза UTC. Хотя бы одно незакрытое окно
    (predicted_at+maturity_days>as_of): immature. Все окна закрыты,
    но не все метки доставлены (available_at>as_of либо нет строки):
    incomplete. Иначе ready, Brier=mean((score-y)**2).
    cohorts: cohort,n,known,status,brier. known считает доставленные
    к as_of метки, brier=NaN вне ready. Общая метрика по всем заказам
    ready, не среднее средних когорт; без ready NaN и n_ready=0.
    Не меняй вход. Дубликаты ID, пустой predictions, плохие
    вероятности/метки/даты, разные as_of, прогноз из будущего: ValueError.
    """
    if not isinstance(predictions, pd.DataFrame) or not isinstance(labels, pd.DataFrame) or predictions.empty:
        raise ValueError("predictions must be a nonempty DataFrame")
    if not isinstance(maturity_days, (int, np.integer)) or isinstance(maturity_days, bool) or maturity_days < 0:
        raise ValueError("maturity_days must be a nonnegative integer")
    if not {"order_id", "predicted_at", "score", "as_of"}.issubset(predictions) or not {"order_id", "y", "available_at"}.issubset(labels):
        raise ValueError("missing required columns")
    p = predictions.copy(deep=True); l = labels.copy(deep=True)
    if p.order_id.isna().any() or l.order_id.isna().any() or p.order_id.duplicated().any() or l.order_id.duplicated().any():
        raise ValueError("order_id must be unique and nonmissing")
    p["score"] = pd.to_numeric(p.score, errors="coerce")
    if p.score.isna().any() or ((p.score < 0) | (p.score > 1)).any():
        raise ValueError("invalid score")
    p["predicted_at"] = pd.to_datetime(p.predicted_at, utc=True, errors="coerce")
    p["as_of"] = pd.to_datetime(p.as_of, utc=True, errors="coerce")
    l["available_at"] = pd.to_datetime(l.available_at, utc=True, errors="coerce")
    if p.predicted_at.isna().any() or p.as_of.isna().any() or l.available_at.isna().any():
        raise ValueError("invalid dates")
    if p.as_of.nunique() != 1 or (p.predicted_at > p.as_of.iloc[0]).any():
        raise ValueError("as_of must be shared and predictions cannot be in the future")
    l["y"] = pd.to_numeric(l.y, errors="coerce")
    if l.y.isna().any() or not l.y.isin([0, 1]).all():
        raise ValueError("labels must be binary")
    as_of = p.as_of.iloc[0]
    merged = p.merge(l, on="order_id", how="left", validate="one_to_one")
    known_mask = merged.available_at.notna() & (merged.available_at <= as_of)
    merged["cohort"] = merged.predicted_at.dt.floor("D")
    rows=[]; ready_frames=[]
    for cohort, group in merged.groupby("cohort", sort=True):
        mature = bool((group.predicted_at + pd.to_timedelta(maturity_days, unit="D") <= as_of).all())
        known = int(known_mask.loc[group.index].sum())
        if not mature: status = "immature"
        elif known < len(group): status = "incomplete"
        else:
            status = "ready"; brier=float(np.mean((group.score.to_numpy()-group.y.to_numpy())**2)); ready_frames.append(group)
        rows.append({"cohort":cohort,"n":len(group),"known":known,"status":status,"brier": brier if status=="ready" else np.nan})
    n_ready=sum(len(x) for x in ready_frames)
    overall=float(np.mean(np.concatenate([(g.score.to_numpy()-g.y.to_numpy())**2 for g in ready_frames]))) if n_ready else np.nan
    return {"cohorts":pd.DataFrame(rows,columns=["cohort","n","known","status","brier"]),"n_ready":int(n_ready),"overall_brier":overall}


def run():
    """Печать отчёта в stdout; запуск не создаёт артефактов."""
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config.json").read_text())
    reference = pd.read_csv(root / "data/reference.csv")
    batches = pd.read_csv(root / "data/batches.csv")
    result = {}
    for scenario, stream in batches.groupby("scenario", sort=False):
        report = monitor(stream.drop(columns="scenario"), reference, config)
        price = report["daily"].query("feature == 'price'")
        candidates = price.loc[price.candidate]
        stats = report["daily"]
        result[scenario] = {"alerts": report["alerts"].to_dict("records"),
                            "price_first_candidate": None if candidates.empty else int(candidates.iloc[0].day),
                            "price_first_psi": None if candidates.empty else float(candidates.iloc[0].psi),
                            "raw_significant": int((stats.p_value < config["alpha"]).sum()),
                            "adjusted_significant": int((stats.p_adjusted < config["alpha"]).sum()),
                            "max_domain_auc": stats.query("feature == 'domain'").statistic.max()}
    perf = delayed_performance(pd.read_csv(root / "data/predictions.csv"),
                               pd.read_csv(root / "data/labels.csv"), 45)
    result["performance"] = {"n_ready": perf["n_ready"], "brier": perf["overall_brier"],
                              "statuses": perf["cohorts"].status.value_counts().to_dict()}
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()))


if __name__ == "__main__":
    run()
