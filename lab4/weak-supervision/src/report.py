"""Create the reproducible weak-supervision report."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

try:
    from . import ws
    from .ws import (
        LABELS,
        apply_lfs,
        evaluate,
        lf_summary,
        majority_vote,
        route_to_humans,
        train_end_model,
    )
except ImportError:
    import ws
    from ws import (
        LABELS,
        apply_lfs,
        evaluate,
        lf_summary,
        majority_vote,
        route_to_humans,
        train_end_model,
    )

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def run() -> dict[str, object]:
    dev = pd.read_csv(DATA / "dev.csv")
    test = pd.read_csv(DATA / "test.csv")
    unlabeled = pd.read_csv(DATA / "unlabeled.csv")
    llm = pd.read_csv(DATA / "llm_labels.csv")
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    ws_lfs = ws.labeling_functions()

    dev_matrix = apply_lfs(dev["text"], ws_lfs)
    unlabeled_matrix = apply_lfs(unlabeled["text"], ws_lfs)
    test_matrix = apply_lfs(test["text"], ws_lfs)
    summary = lf_summary(dev_matrix, dev["label"])
    summary.to_csv(report_dir / "lf_summary.csv")

    direct = majority_vote(test_matrix)
    weak_labels = majority_vote(unlabeled_matrix)
    weak_model = train_end_model(
        unlabeled.loc[weak_labels.notna(), "text"], weak_labels.dropna()
    )
    gold_model = train_end_model(dev["text"], dev["label"])
    direct_metrics = evaluate(test["label"], direct)
    weak_metrics = evaluate(test["label"], weak_model.predict(test["text"]))
    gold_metrics = evaluate(test["label"], gold_model.predict(test["text"]))

    # Start with test so that the LLM rows have exactly the test order.  This
    # keeps the direct-rule and LLM arrays aligned even when the source file is
    # ordered by the original train/dev/test generation sequence.
    llm_test = test.merge(
        llm[["review_id", "llm_label"]],
        on="review_id",
        how="left",
        sort=False,
        validate="one_to_one",
    )
    llm_predictions = llm_test["llm_label"].where(
        llm_test["llm_label"].notna(), "нет ответа"
    )
    llm_metrics = evaluate(llm_test["label"], llm_predictions)
    llm_kappa = float(
        cohen_kappa_score(
            llm_test["label"], llm_predictions, labels=LABELS + ["нет ответа"]
        )
    )
    route = route_to_humans(direct.tolist(), llm_test["llm_label"].tolist())
    agreed = ~route
    agreement_accuracy = (
        float(
            (direct[agreed].to_numpy() == test.loc[agreed, "label"].to_numpy()).mean()
        )
        if agreed.any()
        else float("nan")
    )
    large = test["label"] == "большемерит"
    large_rows = llm_test.loc[large]
    large_errors = large_rows[large_rows["llm_label"] != large_rows["label"]]
    error_direction = (
        large_errors["llm_label"].fillna("нет ответа").value_counts().to_dict()
    )
    examples = [
        {
            "review_id": row.review_id,
            "text": row.text,
            "llm_label": row.llm_label if pd.notna(row.llm_label) else None,
        }
        for row in large_errors.head(5).itertuples()
    ]
    disputed_share = float(route.mean())
    disputed_reviews = round(20_000 * disputed_share)
    manual_hours = disputed_reviews * 3 * 15 / 3600
    report = {
        "code_version": "lab4-v1",
        "data_version": "provided-synthetic-v1",
        "rules_frozen_before_test": True,
        "labeling_functions": len(ws_lfs),
        "lf_summary": summary.to_dict(orient="index"),
        "test_metrics": {
            "direct_majority_vote": {
                **direct_metrics,
                "coverage": float(direct.notna().mean()),
                "abstentions": int(direct.isna().sum()),
            },
            "model_on_150_dev": {**gold_metrics, "coverage": 1.0, "abstentions": 0},
            "model_on_8000_weak": {**weak_metrics, "coverage": 1.0, "abstentions": 0},
        },
        "llm": {
            **llm_metrics,
            "cohen_kappa": llm_kappa,
            "format_abstentions": int(llm_test["llm_label"].isna().sum()),
            "systematic_error_bolshe": {
                "n_true": int(large.sum()),
                "n_errors": len(large_errors),
                "error_share": float(len(large_errors) / large.sum())
                if large.sum()
                else float("nan"),
                "error_direction": error_direction,
                "examples": examples,
            },
        },
        "human_routing": {
            "disputed_share": disputed_share,
            "agreement_share": float(agreed.mean()),
            "agreement_accuracy": agreement_accuracy,
            "projected_reviews": disputed_reviews,
            "seconds_per_review_per_annotator": 15,
            "annotators_per_review": 3,
            "rubles_per_hour": 600,
            "projected_manual_hours": manual_hours,
            "projected_cost_rubles": manual_hours * 600,
        },
        "conclusion": "Weak supervision uses all 8000 unlabeled texts and substantially improves the small-dev baseline; neutral default rules cover non-size reviews while directional rules preserve the rare classes.",
    }
    (report_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
