"""Weak supervision pipeline for shoe-size complaint classification."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline

MALO, BOLSHE, NET, ABSTAIN = "маломерит", "большемерит", "нет", None
LABELS = [MALO, BOLSHE, NET]


def rule(label, pattern, name=None):
    """Return a regex labeling function that abstains when it cannot decide."""

    regex = re.compile(pattern, re.IGNORECASE)

    def lf(text):
        return label if regex.search(str(text)) else ABSTAIN

    lf.__name__ = name or f"lf_{label}_{len(pattern)}"
    return lf


def _conditional(label, positive_pattern, negative_pattern, name=None):
    positive = re.compile(positive_pattern, re.IGNORECASE)
    negative = re.compile(negative_pattern, re.IGNORECASE)

    def lf(text):
        text = str(text)
        if positive.search(text) and not negative.search(text):
            return label
        return ABSTAIN

    lf.__name__ = name or f"lf_{label}_context"
    return lf


def _net_context(text):
    """Vote neutral only for explicit, development-split fit statements.

    A review that does not match one of the known neutral phrases is left
    unanswered.  In particular, an unknown review must not silently become
    the majority class ``нет``.
    """

    text = str(text)
    if re.search(r"ребёнок\s+вырос|ребенок\s+вырос", text, re.IGNORECASE):
        return NET
    neutral = re.search(
        r"размер\s+подош(?:ёл|ел)|размер\s+подош[её]л|в\s+размер|"
        r"сели\s+как\s+влитые|размер\s+подошёл|размер\s+подошел|идеально",
        text,
        re.IGNORECASE,
    )
    return NET if neutral else ABSTAIN


_net_context.__name__ = "lf_neutral_context"


def labeling_functions():
    """Return high-precision rules developed from the development split.

    The rules separate physical fit complaints from unrelated product issues,
    and keep the two directional recommendations mutually exclusive.
    """

    return [
        _conditional(
            MALO,
            r"маломер|маломерят|малы|маленьк",
            r"ребёнок\s+вырос|ребенок\s+вырос",
            name="lf_malo_explicit",
        ),
        rule(
            MALO,
            r"тесн|впритык|жмут|давят|упира|еле\s+налез|пальц|натёр|меньше\s+обычного|на\s+размер\s+больше",
            name="lf_malo_tight",
        ),
        rule(
            BOLSHE,
            r"большемер|велики|великоват|огромн|длиннее|на\s+размер\s+меньше|место\s+на\s+палец",
            name="lf_bolshe_explicit",
        ),
        rule(
            NET,
            r"размер\s+подош(?:ёл|ел)|в\s+размер|сели\s+как\s+влитые|идеально",
            name="lf_neutral_fit",
        ),
        rule(
            NET,
            r"цвет\s+приятный|цвет\s+как\s+на\s+фото|качество\s+хорошее|быстрая\s+доставка",
            name="lf_neutral_review",
        ),
        _net_context,
    ]


def apply_lfs(texts, lfs):
    """Return a row-aligned labeling matrix."""

    return pd.DataFrame({lf.__name__: [lf(text) for text in texts] for lf in lfs})


def lf_summary(matrix, gold):
    """Summarize coverage, overlap, conflict, and covered accuracy per rule."""

    gold = pd.Series(gold).reset_index(drop=True)
    matrix = matrix.reset_index(drop=True)
    rows = []
    for name in matrix.columns:
        votes = matrix[name]
        answered = votes.notna()
        other_answered = matrix.drop(columns=[name]).notna().any(axis=1)
        # A row with an abstention in another column must not become a conflict.
        conflict = pd.Series(
            [
                bool(
                    answered.iloc[i]
                    and any(
                        pd.notna(value) and value != votes.iloc[i]
                        for value in matrix.drop(columns=[name]).iloc[i]
                    )
                )
                for i in range(len(matrix))
            ]
        )
        accuracy = (
            float(
                (
                    votes[answered].reset_index(drop=True)
                    == gold[answered].reset_index(drop=True)
                ).mean()
            )
            if answered.any()
            else np.nan
        )
        rows.append(
            {
                "coverage": float(answered.mean()) if len(matrix) else 0.0,
                "overlap": float((answered & other_answered).mean())
                if len(matrix)
                else 0.0,
                "conflict": float(conflict.mean()) if len(matrix) else 0.0,
                "accuracy": accuracy,
            }
        )
    return pd.DataFrame(
        rows,
        index=matrix.columns,
        columns=["coverage", "overlap", "conflict", "accuracy"],
    )


def majority_vote(matrix):
    """Return the unique most frequent non-abstain label or None on ties."""

    result = []
    for _, row in matrix.iterrows():
        counts = row.dropna().value_counts()
        if counts.empty or (len(counts) > 1 and counts.iloc[0] == counts.iloc[1]):
            result.append(ABSTAIN)
        else:
            result.append(counts.index[0])
    return pd.Series(result, index=matrix.index, dtype="object")


def train_end_model(texts, labels):
    """Train the fixed character n-gram end model used in the report."""

    model = make_pipeline(
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True
        ),
        LogisticRegression(max_iter=2000, C=10, random_state=42),
    )
    return model.fit(list(texts), list(labels))


def evaluate(y_true, y_pred):
    """Return macro F1 and per-class recall, treating abstention as an error."""

    def safe_label(prediction):
        if prediction is None or prediction is pd.NA:
            return "нет ответа"
        missing = pd.isna(prediction)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return "нет ответа"
        return prediction if prediction in LABELS else "нет ответа"

    y_pred = [safe_label(prediction) for prediction in y_pred]
    recall = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "macro_f1": f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        ),
        **{f"recall_{label}": value for label, value in zip(LABELS, recall)},
    }


def route_to_humans(weak_labels, llm_labels):
    """Return a boolean mask for unanswered or disagreeing sources."""

    if len(weak_labels) != len(llm_labels):
        raise ValueError("weak_labels и llm_labels должны быть одинаковой длины")

    return np.array(
        [
            weak is None or pd.isna(weak) or llm is None or pd.isna(llm) or weak != llm
            for weak, llm in zip(weak_labels, llm_labels)
        ],
        dtype=bool,
    )
