from __future__ import annotations

from pydantic import BaseModel, Field


class QualityResponse(BaseModel):
    valid: bool
    brightness: float
    contrast: float
    sharpness: float
    dark_fraction: float
    bright_fraction: float
    reasons: list[str]


class RegionResponse(BaseModel):
    x: int
    y: int
    width: int
    height: int
    area: int
    peak_score: float


class PredictionResponse(BaseModel):
    decision: str
    severity: str
    anomaly_score: float
    threshold: float
    latency_ms: float
    quality: QualityResponse
    regions: list[RegionResponse]
    heatmap_png_base64: str | None = Field(default=None)
    overlay_png_base64: str | None = Field(default=None)
