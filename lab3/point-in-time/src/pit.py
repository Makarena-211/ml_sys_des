"""Point-in-time correct feature and delayed-label construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KEY = ["user_id", "prediction_time"]
FEATURES = ["views_7d", "carts_7d", "orders_30d", "days_since_last_order"]
DEFAULT_HORIZON = pd.Timedelta(days=7)
DEFAULT_LABEL_DELAY = pd.Timedelta(days=1)


def load(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    events = pd.read_csv(
        data_dir / "events.csv", parse_dates=["event_time", "ingested_at"]
    )
    points = pd.read_csv(
        data_dir / "prediction_points.csv", parse_dates=["prediction_time"]
    )
    return events, points


def _copy_and_validate(
    points: pd.DataFrame, events: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    points = points.copy()
    events = events.copy()
    missing_point_columns = set(KEY).difference(points.columns)
    missing_event_columns = {
        "user_id",
        "event_time",
        "event_type",
        "ingested_at",
    }.difference(events.columns)
    if missing_point_columns:
        raise ValueError(f"points missing columns: {sorted(missing_point_columns)}")
    if missing_event_columns:
        raise ValueError(f"events missing columns: {sorted(missing_event_columns)}")
    points["prediction_time"] = pd.to_datetime(points["prediction_time"])
    events["event_time"] = pd.to_datetime(events["event_time"])
    events["ingested_at"] = pd.to_datetime(events["ingested_at"])
    return points, events


def build_features(points: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Build one point-in-time feature row per prediction point."""

    points, events = _copy_and_validate(points, events)
    events_by_user = {
        user_id: group for user_id, group in events.groupby("user_id", sort=False)
    }
    rows: list[dict[str, Any]] = []
    for point in points.itertuples(index=False):
        prediction_time = point.prediction_time
        user_events = events_by_user.get(point.user_id, events.iloc[0:0])
        history = user_events[
            (user_events["event_time"] < prediction_time)
            & (user_events["ingested_at"] <= prediction_time)
        ]
        last_7_days = history[
            history["event_time"] > prediction_time - pd.Timedelta(days=7)
        ]
        last_30_days = history[
            history["event_time"] > prediction_time - pd.Timedelta(days=30)
        ]
        orders = last_30_days[last_30_days["event_type"] == "order"]
        last_order = orders["event_time"].max() if not orders.empty else pd.NaT
        days_since = (
            (prediction_time - last_order).total_seconds() / 86400.0
            if pd.notna(last_order)
            else np.nan
        )
        rows.append(
            {
                "user_id": point.user_id,
                "prediction_time": prediction_time,
                "views_7d": int((last_7_days["event_type"] == "view").sum()),
                "carts_7d": int((last_7_days["event_type"] == "cart").sum()),
                "orders_30d": len(orders),
                "days_since_last_order": days_since,
            }
        )
    return pd.DataFrame(rows, columns=KEY + FEATURES)


def build_labels(
    points: pd.DataFrame,
    events: pd.DataFrame,
    snapshot_time: pd.Timestamp | str,
    horizon: pd.Timedelta = DEFAULT_HORIZON,
    label_delay: pd.Timedelta = DEFAULT_LABEL_DELAY,
) -> pd.DataFrame:
    """Build mature labels; return pandas nullable Int64 for unknown labels."""

    points, events = _copy_and_validate(points, events)
    snapshot_time = pd.Timestamp(snapshot_time)
    events_by_user = {
        user_id: group for user_id, group in events.groupby("user_id", sort=False)
    }
    rows: list[dict[str, Any]] = []
    for point in points.itertuples(index=False):
        prediction_time = point.prediction_time
        mature = prediction_time + horizon + label_delay <= snapshot_time
        label: Any = pd.NA
        if mature:
            user_events = events_by_user.get(point.user_id, events.iloc[0:0])
            orders = user_events[
                (user_events["event_type"] == "order")
                & (user_events["event_time"] > prediction_time)
                & (user_events["event_time"] <= prediction_time + horizon)
                & (user_events["ingested_at"] <= snapshot_time)
            ]
            label = int(not orders.empty)
        rows.append(
            {
                "user_id": point.user_id,
                "prediction_time": prediction_time,
                "label": label,
            }
        )
    result = pd.DataFrame(rows, columns=KEY + ["label"])
    result["label"] = result["label"].astype("Int64")
    return result


def build_dataset(
    points: pd.DataFrame,
    events: pd.DataFrame,
    snapshot_time: pd.Timestamp | str,
) -> pd.DataFrame:
    """Join features and labels and remove rows whose labels are not mature."""

    result = build_features(points, events).merge(
        build_labels(points, events, snapshot_time),
        on=KEY,
        how="left",
        validate="one_to_one",
    )
    return result.loc[result["label"].notna()].reset_index(drop=True)


def time_split(
    dataset: pd.DataFrame,
    train_end: pd.Timestamp | str,
    valid_start: pd.Timestamp | str,
    valid_end: pd.Timestamp | str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by prediction time and enforce the label-maturity gap."""

    train_end, valid_start, valid_end = map(
        pd.Timestamp, (train_end, valid_start, valid_end)
    )
    if valid_end <= valid_start:
        raise ValueError("valid_end must be after valid_start")
    if valid_start - train_end < pd.Timedelta(days=8):
        raise ValueError("valid_start must be at least eight days after train_end")
    prediction_time = pd.to_datetime(dataset["prediction_time"])
    train = dataset.loc[prediction_time < train_end].copy()
    valid = dataset.loc[
        (prediction_time >= valid_start) & (prediction_time < valid_end)
    ].copy()
    return train.reset_index(drop=True), valid.reset_index(drop=True)


def _equal(expected: Any, actual: Any) -> bool:
    expected_missing = bool(pd.isna(expected))
    actual_missing = bool(pd.isna(actual))
    if expected_missing or actual_missing:
        return expected_missing and actual_missing
    if isinstance(expected, (float, np.floating)) or isinstance(
        actual, (float, np.floating)
    ):
        return bool(np.isclose(float(expected), float(actual)))
    return bool(expected == actual)


def leakage_audit(
    dataset: pd.DataFrame,
    events: pd.DataFrame,
    snapshot_time: pd.Timestamp | str,
) -> pd.DataFrame:
    """Compare a supplied dataset with a fresh point-in-time rebuild."""

    points = dataset[KEY].copy()
    expected = build_features(points, events).merge(
        build_labels(points, events, snapshot_time), on=KEY, validate="one_to_one"
    )
    actual = dataset.reset_index(drop=True)
    differences: list[dict[str, Any]] = []
    for index, expected_row in expected.iterrows():
        actual_row = actual.iloc[index]
        for column in FEATURES + ["label"]:
            expected_value = expected_row[column]
            actual_value = actual_row[column] if column in actual.columns else pd.NA
            if not _equal(expected_value, actual_value):
                differences.append(
                    {
                        "user_id": expected_row["user_id"],
                        "prediction_time": expected_row["prediction_time"],
                        "column": column,
                        "expected": expected_value,
                        "actual": actual_value,
                    }
                )
    return pd.DataFrame(
        differences,
        columns=["user_id", "prediction_time", "column", "expected", "actual"],
    )
