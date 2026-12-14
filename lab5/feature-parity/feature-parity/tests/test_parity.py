import math

import pytest

ITEM = {"category": "кроссовки", "price_rub": 6000.0}
VOCAB = {"кроссовки", "кеды"}
AS_OF = "2026-09-10T10:00:00Z"


def ev(event_id, t, arrived=None, category="кроссовки"):
    return {"event_id": event_id, "event_time": t, "ingested_at": arrived or t, "category": category}


def test_window_borders_and_late_events(parity):
    events = [
        ev("e1", "2026-09-09T10:00:00Z"),                          # left border included
        ev("e2", "2026-09-09T09:59:59Z"),                          # older than 24 hours
        ev("e3", "2026-09-10T09:30:00Z", category="кеды"),
        ev("e4", "2026-09-10T09:50:00Z", "2026-09-10T10:02:00Z"),  # arrived after the prediction
        ev("e5", "2026-09-10T10:00:00Z"),                          # right border excluded
    ]
    f = parity.make_features(events, ITEM, AS_OF, VOCAB)
    assert f["views_24h"] == 2
    assert f["views_cat_24h"] == 1
    assert f["minutes_since_last_view"] == pytest.approx(30.0)


def test_duplicate_deliveries_count_once(parity):
    events = [ev("e1", "2026-09-10T09:00:00Z"), ev("e1", "2026-09-10T09:00:00Z", "2026-09-10T09:00:30Z")]
    assert parity.make_features(events, ITEM, AS_OF, VOCAB)["views_24h"] == 1


def test_no_history(parity):
    f = parity.make_features([], ITEM, AS_OF, VOCAB)
    assert f["views_24h"] == 0 and f["views_cat_24h"] == 0
    assert f["minutes_since_last_view"] is None


def test_hour_uses_moscow_time(parity):
    f = parity.make_features([], ITEM, "2026-09-10T21:00:00Z", VOCAB)  # 00:00 in Moscow
    assert f["hour_sin"] == pytest.approx(0.0, abs=1e-12)
    assert f["hour_cos"] == pytest.approx(1.0)


def test_unknown_category(parity):
    f = parity.make_features([], {"category": "термоноски", "price_rub": 300}, AS_OF, VOCAB)
    assert f["category"] == "OTHER"
    assert f["price_rub"] == 300.0


def test_compare_ignores_order_and_small_float_noise(parity):
    a = {"views_24h": 3, "price_rub": 6000.0, "category": "кеды"}
    b = {"category": "кеды", "price_rub": 6000.0000001, "views_24h": 3}
    assert parity.compare(a, b) == []


def test_compare_reports_field_and_values(parity):
    a = {"views_24h": 3, "price_rub": 6000.0, "minutes_since_last_view": None}
    b = {"views_24h": 4, "price_rub": 600000.0, "minutes_since_last_view": 5.0}
    found = {field: (x, y) for field, x, y in parity.compare(a, b)}
    assert found == {"views_24h": (3, 4), "price_rub": (6000.0, 600000.0), "minutes_since_last_view": (None, 5.0)}


def test_compare_missing_field(parity):
    fields = [p[0] for p in parity.compare({"views_24h": 1, "category": "кеды"}, {"views_24h": 1})]
    assert fields == ["category"]


def test_report_on_lab_data(parity, data_dir):
    events, items, requests, vocab, online = parity.load(data_dir)
    offline = parity.batch_features(events, items, requests, vocab)
    report = parity.parity_report(offline, online)
    assert report["requests"] == 600
    assert report["mismatched_requests"] == 88
    assert report["mismatches_by_field"] == {"category": 4, "price_rub": 80, "views_24h": 6, "views_cat_24h": 2}
    assert report["max_abs_error"]["price_rub"] > 1000
    assert "minutes_since_last_view" not in report["mismatches_by_field"]
    assert all(set(e) == {"request_id", "field", "offline", "online"} for e in report["examples"])
