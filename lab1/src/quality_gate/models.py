"""Pydantic models and validation helpers for event records."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr, ValidationError, field_validator
from pydantic_core import PydanticCustomError


class Event(BaseModel):
    """The supported event contract; extra source fields are retained."""

    model_config = ConfigDict(extra="allow", strict=True)

    event_id: StrictStr
    timestamp: StrictStr
    user_id: StrictInt
    item_id: StrictInt
    event_type: Literal["view", "click", "purchase"]

    @field_validator("event_id")
    @classmethod
    def event_id_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise PydanticCustomError("range_event_id", "event_id must not be blank")
        return value

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_have_timezone(cls, value: str) -> str:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise PydanticCustomError(
                "schema_timestamp_invalid", "timestamp is not a valid ISO 8601 date-time"
            ) from error
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise PydanticCustomError(
                "schema_timestamp_invalid", "timestamp must include a timezone"
            )
        return value

    @field_validator("user_id", "item_id")
    @classmethod
    def identifiers_must_be_positive(cls, value: int, info: Any) -> int:
        if value <= 0:
            raise PydanticCustomError(
                f"range_{info.field_name}",
                "{field_name} must be positive",
                {"field_name": info.field_name},
            )
        return value

    @field_validator("event_type", mode="before")
    @classmethod
    def event_type_must_be_supported(cls, value: Any) -> Any:
        if isinstance(value, str) and value not in {"view", "click", "purchase"}:
            raise PydanticCustomError("range_event_type", "event_type is not supported")
        return value


REQUIRED_FIELDS = ("event_id", "timestamp", "user_id", "item_id", "event_type")


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO 8601 timestamp and return a timezone-aware datetime."""

    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return parsed


def model_errors(error: ValidationError) -> list[str]:
    """Convert Pydantic errors into stable, readable quality-gate reasons."""

    reasons: list[str] = []
    for detail in error.errors():
        field = str(detail["loc"][0]) if detail["loc"] else "event"
        error_type = detail["type"]
        if error_type.startswith("range_"):
            reasons.append(f"range:{error_type.removeprefix('range_')}")
        elif error_type == "schema_timestamp_invalid":
            reasons.append("schema:timestamp_invalid")
        elif field in {"user_id", "item_id"}:
            reasons.append(f"schema:{field}_type")
        elif field == "event_type":
            reasons.append("schema:event_type_type")
        elif field in {"event_id", "timestamp"}:
            reasons.append(f"schema:{field}_type")
        else:
            reasons.append(f"schema:{field}_invalid")
    return list(dict.fromkeys(reasons))


def validate_event(
    event: Any,
    now: datetime,
    max_age_seconds: int = 24 * 60 * 60,
) -> tuple[Event | None, list[str]]:
    """Validate one decoded JSON value and return its model and rejection reasons."""

    if not isinstance(event, dict):
        return None, ["schema:event_not_object"]

    missing_fields = [field for field in REQUIRED_FIELDS if field not in event]
    if missing_fields:
        return None, [f"schema:{field}_missing" for field in missing_fields]

    try:
        model = Event.model_validate(event)
    except ValidationError as error:
        return None, model_errors(error)

    event_time = parse_timestamp(model.timestamp)
    normalized_now = now
    if normalized_now.tzinfo is None or normalized_now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    normalized_now = normalized_now.astimezone(event_time.tzinfo)

    reasons: list[str] = []
    if event_time > normalized_now:
        reasons.append("freshness:future")
    elif (normalized_now - event_time).total_seconds() > max_age_seconds:
        reasons.append("freshness:too_old")

    if reasons:
        return None, reasons
    return model, []
