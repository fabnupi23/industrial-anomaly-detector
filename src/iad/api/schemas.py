"""Request and response models for the scoring API."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from iad.data.schema import SENSORS


class Reading(BaseModel):
    """One timestamped measurement of all eight sensors."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "timestamp": "2026-01-05T08:00:00Z",
                "accel1_rms": 0.21,
                "accel2_rms": 0.27,
                "current": 2.2,
                "pressure": 0.38,
                "temperature": 89.6,
                "thermocouple": 26.9,
                "voltage": 237.4,
                "flow_rate": 121.8,
            }
        },
    )

    timestamp: datetime
    accel1_rms: float
    accel2_rms: float
    current: float
    pressure: float
    temperature: float
    thermocouple: float
    voltage: float
    flow_rate: float

    @field_validator(*SENSORS)
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    readings: list[Reading] = Field(min_length=1)


class PointScore(BaseModel):
    timestamp: datetime
    score: float | None = Field(description="None until a full window is available")
    is_anomaly: bool


class Event(BaseModel):
    start: datetime
    end: datetime
    points: int
    max_score: float


class ScoreSummary(BaseModel):
    points: int
    scored: int
    anomalies: int
    events: int


class ScoreResponse(BaseModel):
    model: str
    kind: str
    window: int
    threshold: float
    summary: ScoreSummary
    events: list[Event]
    points: list[PointScore]


class ModelInfo(BaseModel):
    name: str
    kind: str
    window: int
    baseline_points: int | None = Field(
        description="When set, the first N readings of each request are the stream's baseline "
        "period: used for normalisation and never flagged"
    )
    threshold: float
    threshold_quantile: float
    sensors: list[str]
    dataset: str | None
    created_at: str
    signed: bool
    evaluation: dict[str, Any] | None


class ModelDetail(ModelInfo):
    params: dict[str, Any]
    training: dict[str, Any]
    description: str


class Health(BaseModel):
    status: str
    version: str


class Readiness(BaseModel):
    status: str
    models: int
    failed: list[str]
