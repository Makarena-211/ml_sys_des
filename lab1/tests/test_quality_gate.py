"""Unit and integration tests for the event quality gate."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from quality_gate.generate_data import example_events, write_jsonl
from quality_gate.models import Event, validate_event
from quality_gate.processor import process_jsonl

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def valid_event(**updates: object) -> dict[str, object]:
    event: dict[str, object] = {
        "event_id": "evt-test",
        "timestamp": "2026-01-01T11:55:00Z",
        "user_id": 17,
        "item_id": 42,
        "event_type": "click",
    }
    event.update(updates)
    return event


def test_event_model_keeps_extra_fields() -> None:
    model = Event.model_validate(valid_event(source_version="v2"))
    assert model.model_dump()["source_version"] == "v2"


def test_boolean_is_not_an_integer_identifier() -> None:
    _, reasons = validate_event(valid_event(user_id=True), NOW)
    assert reasons == ["schema:user_id_type"]


def test_missing_required_field_has_field_name() -> None:
    event = valid_event()
    del event["timestamp"]
    _, reasons = validate_event(event, NOW)
    assert reasons == ["schema:timestamp_missing"]


def test_range_errors_are_explicit() -> None:
    _, reasons = validate_event(valid_event(user_id=0, event_type="share"), NOW)
    assert set(reasons) == {"range:user_id", "range:event_type"}


def test_invalid_timestamp_is_rejected() -> None:
    _, reasons = validate_event(valid_event(timestamp="yesterday"), NOW)
    assert reasons == ["schema:timestamp_invalid"]


def test_freshness_includes_exact_lower_boundary() -> None:
    boundary = NOW - timedelta(hours=24)
    event = valid_event(timestamp=boundary.isoformat().replace("+00:00", "Z"))
    model, reasons = validate_event(event, NOW)
    assert model is not None
    assert reasons == []


def test_freshness_rejects_instant_before_lower_boundary() -> None:
    too_old = NOW - timedelta(hours=24, microseconds=1)
    event = valid_event(timestamp=too_old.isoformat().replace("+00:00", "Z"))
    _, reasons = validate_event(event, NOW)
    assert reasons == ["freshness:too_old"]


def test_freshness_rejects_future_event() -> None:
    event = valid_event(timestamp=(NOW + timedelta(microseconds=1)).isoformat())
    _, reasons = validate_event(event, NOW)
    assert reasons == ["freshness:future"]


def _run_files(tmp_path: Path, rows: list[str]) -> dict[str, object]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    input_path = tmp_path / "input.jsonl"
    input_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return process_jsonl(
        input_path,
        tmp_path / "accepted.jsonl",
        tmp_path / "quarantine.jsonl",
        tmp_path / "metrics.json",
        NOW,
    )


def test_example_dataset_has_expected_totals(tmp_path: Path) -> None:
    input_path = tmp_path / "events.jsonl"
    write_jsonl(input_path, example_events())
    report = process_jsonl(
        input_path,
        tmp_path / "accepted.jsonl",
        tmp_path / "quarantine.jsonl",
        tmp_path / "metrics.json",
        NOW,
    )
    assert (report["processed"], report["accepted"], report["quarantined"]) == (5, 2, 3)
    assert report["error_counts"] == {"schema": 0, "range": 1, "uniqueness": 1, "freshness": 1}


def test_bad_date_is_quarantined_and_next_record_is_processed(tmp_path: Path) -> None:
    rows = [
        json.dumps(valid_event(timestamp="nonsense")),
        json.dumps(valid_event(event_id="evt-next")),
    ]
    report = _run_files(tmp_path, rows)
    quarantine = (tmp_path / "quarantine.jsonl").read_text(encoding="utf-8")
    accepted = (tmp_path / "accepted.jsonl").read_text(encoding="utf-8").splitlines()
    assert report["accepted"] == 1
    assert len(accepted) == 1
    assert "schema:timestamp_invalid" in quarantine


def test_duplicate_is_quarantined_and_only_accepted_once(tmp_path: Path) -> None:
    event = valid_event()
    rows = [json.dumps(event), json.dumps(event)]
    report = _run_files(tmp_path, rows)
    assert report["accepted"] == 1
    quarantine = json.loads((tmp_path / "quarantine.jsonl").read_text(encoding="utf-8"))
    assert quarantine["reasons"] == ["uniqueness:duplicate_event_id"]


def test_invalid_event_does_not_reserve_its_id(tmp_path: Path) -> None:
    invalid = valid_event(user_id=0)
    repaired = valid_event()
    report = _run_files(tmp_path, [json.dumps(invalid), json.dumps(repaired)])
    assert report["accepted"] == 1
    assert report["error_counts"]["range"] == 1  # type: ignore[index]


def test_invalid_json_is_preserved_as_text(tmp_path: Path) -> None:
    _run_files(tmp_path, ["{not-json", json.dumps(valid_event(event_id="after"))])
    quarantine = json.loads((tmp_path / "quarantine.jsonl").read_text(encoding="utf-8"))
    assert quarantine["event"] == "{not-json"
    assert quarantine["reasons"] == ["schema:invalid_json"]


def test_empty_input_has_zero_counts_and_shares(tmp_path: Path) -> None:
    report = _run_files(tmp_path, [])
    assert report["processed"] == 0
    assert report["accepted"] == 0
    assert report["quarantined"] == 0
    assert report["rejected_share"] == 0.0
    assert set(report["error_shares"].values()) == {0.0}  # type: ignore[union-attr]


def test_output_write_error_fails_without_success_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input.jsonl"
    input_path.write_text(json.dumps(valid_event()) + "\n", encoding="utf-8")
    accepted_path = tmp_path / "accepted.jsonl"
    report_path = tmp_path / "metrics.json"
    original_open = Path.open

    def fail_accepted_temp(self: Path, *args: object, **kwargs: object):
        if self.name.startswith(".accepted.jsonl."):
            raise OSError("simulated output failure")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_accepted_temp)
    with pytest.raises(OSError, match="simulated output failure"):
        process_jsonl(input_path, accepted_path, tmp_path / "quarantine.jsonl", report_path, NOW)
    assert not report_path.exists()


def test_output_paths_must_not_overwrite_input(tmp_path: Path) -> None:
    input_path = tmp_path / "input.jsonl"
    input_path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="paths must be different"):
        process_jsonl(
            input_path,
            input_path,
            tmp_path / "quarantine.jsonl",
            tmp_path / "metrics.json",
            NOW,
        )


def test_list_and_set_dedupe_have_same_results(tmp_path: Path) -> None:
    rows = [json.dumps(valid_event(event_id=f"evt-{index}")) for index in range(20)]
    rows.extend(json.dumps(valid_event(event_id="evt-0")) for _ in range(5))
    set_report = _run_files(tmp_path / "set", rows)
    input_path = tmp_path / "list" / "input.jsonl"
    input_path.parent.mkdir(parents=True)
    input_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    list_report = process_jsonl(
        input_path,
        input_path.parent / "accepted.jsonl",
        input_path.parent / "quarantine.jsonl",
        input_path.parent / "metrics.json",
        NOW,
        dedupe_strategy="list",
    )
    assert (set_report["processed"], set_report["accepted"], set_report["quarantined"]) == (
        list_report["processed"],
        list_report["accepted"],
        list_report["quarantined"],
    )
