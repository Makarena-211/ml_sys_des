"""Event types and explicit domain errors."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


class EventError(ValueError):
    """Base class for invalid input events."""


class InvalidEventError(EventError):
    """An event is malformed or has an incompatible schema."""


class LateEventError(EventError):
    """An event is beyond the configured lateness policy."""


@dataclass(frozen=True, slots=True)
class ViewEvent:
    """One product view with event time and optional arrival time."""

    event_id: str
    product_id: str
    event_time: datetime
    event_type: str = "view"
    arrival_time: datetime | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ViewEvent:
        if not isinstance(raw, dict):
            raise InvalidEventError("event must be a JSON object")
        required = ("event_id", "product_id", "event_time")
        missing = [field for field in required if field not in raw]
        if missing:
            raise InvalidEventError(f"missing fields: {', '.join(missing)}")
        if not isinstance(raw["event_id"], str) or not raw["event_id"].strip():
            raise InvalidEventError("event_id must be a non-empty string")
        if not isinstance(raw["product_id"], str) or not raw["product_id"].strip():
            raise InvalidEventError("product_id must be a non-empty string")
        event_type = raw.get("event_type", "view")
        if event_type != "view":
            raise InvalidEventError("only event_type=view is supported")
        event_time = _parse_datetime(raw["event_time"], "event_time")
        arrival_value = raw.get("arrival_time")
        arrival_time = _parse_datetime(arrival_value, "arrival_time") if arrival_value else None
        return cls(raw["event_id"], raw["product_id"], event_time, event_type, arrival_time)

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "product_id": self.product_id,
            "event_time": self.event_time.isoformat(),
            "event_type": self.event_type,
            **({"arrival_time": self.arrival_time.isoformat()} if self.arrival_time else {}),
        }


def _parse_datetime(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise InvalidEventError(f"{field} must be an ISO 8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise InvalidEventError(f"{field} is not a valid ISO 8601 datetime") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise InvalidEventError(f"{field} must include a timezone")
    return parsed
