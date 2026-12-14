import math

import pandas as pd
import pytest

T = pd.Timestamp
PT = T("2026-09-10 12:00")
SNAPSHOT = T("2026-10-01")


def frame(rows):
    events = pd.DataFrame(rows, columns=["user_id", "event_time", "event_type", "amount", "ingested_at"])
    events["event_time"] = pd.to_datetime(events["event_time"])
    events["ingested_at"] = pd.to_datetime(events["ingested_at"])
    return events


@pytest.fixture
def events():
    return frame([
        ("u1", "2026-09-10 11:00", "view", 0, "2026-09-10 11:01"),   # counted
        ("u1", "2026-09-10 11:59", "view", 0, "2026-09-10 12:30"),   # arrived after the prediction
        ("u1", "2026-09-10 12:00", "view", 0, "2026-09-10 12:00"),   # same moment: not in the past
        ("u1", "2026-09-02 11:00", "view", 0, "2026-09-02 11:00"),   # older than 7 days
        ("u1", "2026-09-08 10:00", "cart", 0, "2026-09-08 10:00"),   # counted
        ("u1", "2026-08-21 12:00", "order", 4500, "2026-08-21 12:01"),  # 20 days before: counted, last order
        ("u1", "2026-08-01 12:00", "order", 3000, "2026-08-01 12:00"),  # 40 days before: outside 30 days
        ("u1", "2026-09-13 12:00", "order", 2000, "2026-09-13 12:05"),  # inside the label window
    ])


@pytest.fixture
def points():
    return pd.DataFrame({"user_id": ["u1", "u2"], "prediction_time": [PT, PT]})


def row(df, user):
    return df[df["user_id"] == user].iloc[0]


def test_features_use_only_known_past(pit, points, events):
    features = pit.build_features(points, events)
    u1 = row(features, "u1")
    assert (u1["views_7d"], u1["carts_7d"], u1["orders_30d"]) == (1, 1, 1)
    assert u1["days_since_last_order"] == pytest.approx(20.0)


def test_features_for_user_without_history(pit, points, events):
    u2 = row(pit.build_features(points, events), "u2")
    assert (u2["views_7d"], u2["carts_7d"], u2["orders_30d"]) == (0, 0, 0)
    assert math.isnan(u2["days_since_last_order"])


def test_one_row_per_prediction_point(pit, points, events):
    features = pit.build_features(points, events)
    assert len(features) == len(points)
    assert not features.duplicated(["user_id", "prediction_time"]).any()


def test_label_window_borders(pit, points):
    def label_for(order_time):
        events = frame([("u1", order_time, "order", 1000, order_time)])
        return row(pit.build_labels(points, events, SNAPSHOT), "u1")["label"]

    assert label_for("2026-09-10 12:00") == 0   # at prediction time: not after it
    assert label_for("2026-09-17 12:00") == 1   # exactly prediction_time + 7 days
    assert label_for("2026-09-17 12:00:01") == 0


def test_label_unknown_while_window_open(pit, points, events):
    early_snapshot = T("2026-09-18 00:00")  # window closes 09-17 12:00, but late events need one more day
    labels = pit.build_labels(points, events, early_snapshot)
    assert labels["label"].isna().all()
    labels = pit.build_labels(points, events, T("2026-09-18 12:00"))
    assert row(labels, "u1")["label"] == 1 and row(labels, "u2")["label"] == 0


def test_label_ignores_events_not_arrived_by_snapshot(pit, points):
    events = frame([("u1", "2026-09-12 12:00", "order", 1000, "2026-10-02 00:00")])
    assert row(pit.build_labels(points, events, SNAPSHOT), "u1")["label"] == 0


def test_dataset_drops_unknown_labels(pit, data_dir):
    events, points = pit.load(data_dir)
    dataset = pit.build_dataset(points, events, SNAPSHOT)
    assert len(dataset) == 1070
    assert int(dataset["label"].sum()) == 430
    assert (dataset["prediction_time"] + pd.Timedelta(days=8) <= SNAPSHOT).all()


def test_time_split(pit, data_dir):
    events, points = pit.load(data_dir)
    dataset = pit.build_dataset(points, events, SNAPSHOT)
    train, valid = pit.time_split(dataset, T("2026-08-24"), T("2026-09-01"), T("2026-09-24"))
    assert train["prediction_time"].max() < T("2026-08-24")
    assert (train["prediction_time"] + pd.Timedelta(days=8) <= T("2026-09-01")).all()
    assert valid["prediction_time"].min() >= T("2026-09-01")
    assert (len(train), len(valid)) == (488, 420)
    with pytest.raises(ValueError):
        pit.time_split(dataset, T("2026-09-01"), T("2026-08-25"), T("2026-09-24"))


def test_time_split_rejects_gap_without_delivery_delay(pit):
    dataset = pd.DataFrame({"prediction_time": [T("2026-08-24 23:59")]})
    # Seven days close the event window, but the label is not ready until 09-01 23:59.
    with pytest.raises(ValueError):
        pit.time_split(dataset, T("2026-08-25"), T("2026-09-01"), T("2026-09-24"))


def test_time_split_boundaries(pit):
    dataset = pd.DataFrame({"prediction_time": [
        T("2026-08-23 23:59"), T("2026-08-24"), T("2026-08-31 23:59"),
        T("2026-09-01"), T("2026-09-23 23:59"), T("2026-09-24"),
    ]})
    train, valid = pit.time_split(dataset, T("2026-08-24"), T("2026-09-01"), T("2026-09-24"))
    assert train["prediction_time"].tolist() == [T("2026-08-23 23:59")]
    assert valid["prediction_time"].tolist() == [T("2026-09-01"), T("2026-09-23 23:59")]


@pytest.mark.parametrize("valid_end", [T("2026-08-31"), T("2026-09-01")])
def test_time_split_rejects_empty_or_reversed_validation_period(pit, valid_end):
    dataset = pd.DataFrame({"prediction_time": [T("2026-08-23")]})
    with pytest.raises(ValueError):
        pit.time_split(dataset, T("2026-08-24"), T("2026-09-01"), valid_end)


def test_audit_clean_dataset_has_no_findings(pit, data_dir):
    events, points = pit.load(data_dir)
    dataset = pit.build_dataset(points, events, SNAPSHOT)
    assert len(pit.leakage_audit(dataset, events, SNAPSHOT)) == 0


def test_audit_finds_all_mistakes(pit, data_dir):
    events, _ = pit.load(data_dir)
    suspicious = pd.read_csv(data_dir / "suspicious_dataset.csv", parse_dates=["prediction_time"])
    audit = pit.leakage_audit(suspicious, events, SNAPSHOT)
    assert list(audit.columns) == ["user_id", "prediction_time", "column", "expected", "actual"]
    found = set(audit["column"])
    assert {"views_7d", "orders_30d", "label"} <= found
    open_window = suspicious["prediction_time"] + pd.Timedelta(days=8) > SNAPSHOT
    flagged = audit[audit["column"] == "label"].set_index(["user_id", "prediction_time"]).index
    expected = suspicious[open_window].set_index(["user_id", "prediction_time"]).index
    assert expected.isin(flagged).all()
