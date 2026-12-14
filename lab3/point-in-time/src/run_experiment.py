"""Run leakage audit and model comparison for the supplied lab data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.pit import FEATURES, build_dataset, leakage_audit, load, time_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SNAPSHOT = pd.Timestamp("2026-10-01")


def _auc(train: pd.DataFrame, valid: pd.DataFrame) -> float:
    model = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.08,
        random_state=42,
    )
    model.fit(train[FEATURES], train["label"].astype(int))
    return float(
        roc_auc_score(
            valid["label"].astype(int), model.predict_proba(valid[FEATURES])[:, 1]
        )
    )


def run() -> dict[str, object]:
    events, points = load(DATA)
    correct = build_dataset(points, events, SNAPSHOT)
    suspicious = pd.read_csv(
        DATA / "suspicious_dataset.csv", parse_dates=["prediction_time"]
    )
    audit = leakage_audit(suspicious, events, SNAPSHOT)
    train_end = pd.Timestamp("2026-08-24")
    valid_start = pd.Timestamp("2026-09-01")
    valid_end = pd.Timestamp("2026-09-24")
    train, valid = time_split(correct, train_end, valid_start, valid_end)
    common_keys = ["user_id", "prediction_time"]
    common = correct[common_keys].merge(suspicious[common_keys], on=common_keys)
    correct_common = correct.merge(common, on=common_keys)
    suspicious_common = suspicious.merge(common, on=common_keys)
    random_train, random_valid = train_test_split(
        correct_common,
        test_size=0.25,
        random_state=42,
        stratify=correct_common["label"],
    )
    bad_train, bad_valid = train_test_split(
        suspicious_common,
        test_size=0.25,
        random_state=42,
        stratify=suspicious_common["label"],
    )
    report = {
        "code_version": "lab3-v1",
        "data_version": "starter-data",
        "snapshot_time": str(SNAPSHOT),
        "model": {
            "name": "HistGradientBoostingClassifier",
            "max_iter": 100,
            "learning_rate": 0.08,
            "seed": 42,
        },
        "rows": {
            "points": len(points),
            "correct": len(correct),
            "suspicious": len(suspicious),
            "common": len(common),
        },
        "roc_auc": {
            "correct_time_split": _auc(train, valid),
            "correct_random_split": _auc(random_train, random_valid),
            "suspicious_random_common_points": _auc(bad_train, bad_valid),
        },
        "audit_differences": len(audit),
        "audit_columns": audit["column"].value_counts().to_dict(),
        "explanation": "Random split mixes time periods; suspicious values include future or incorrect point-in-time information.",
    }
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    (report_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    audit.to_csv(report_dir / "leakage_audit.csv", index=False)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
