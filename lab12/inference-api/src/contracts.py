"""Готовые схемы API и настройки. Студенту менять их не требуется."""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
FEATURE_NAMES = ("log_amount", "account_age", "prior_orders", "recent_orders_1h")
REASONS = Literal["feature_timeout", "feature_unavailable", "feature_missing", "model_unavailable"]


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    store_key: str = Field(pattern=r"^k[0-9]{6}$")
    amount_rub: float = Field(gt=0, le=1_000_000)
    account_age_days: int = Field(ge=0, le=36500)
    prior_orders: int = Field(ge=0, le=1_000_000)


class Prediction(BaseModel):
    request_id: str
    model_version: str
    probability: float | None = Field(default=None, ge=0, le=1)
    decision: Literal["approve", "review"]
    source: Literal["model", "rule"]
    degraded: bool
    degradation_reasons: list[REASONS]
    latency_ms: float = Field(ge=0)
    served_at: str


@dataclass(frozen=True)
class Settings:
    artifact_dir: Path = ROOT / "artifacts"
    log_path: Path = ROOT / "reports" / "predictions.jsonl"
    feature_timeout_s: float = 0.020

    def __post_init__(self):
        if not 0 < self.feature_timeout_s <= 1:
            raise ValueError("feature_timeout_s must be in (0, 1]")
