from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class QualityReport:
    valid: bool
    brightness: float
    contrast: float
    sharpness: float
    dark_fraction: float
    bright_fraction: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "brightness": round(self.brightness, 4),
            "contrast": round(self.contrast, 4),
            "sharpness": round(self.sharpness, 4),
            "dark_fraction": round(self.dark_fraction, 6),
            "bright_fraction": round(self.bright_fraction, 6),
            "reasons": self.reasons,
        }


@dataclass(slots=True)
class DefectRegion:
    x: int
    y: int
    width: int
    height: int
    area: int
    peak_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "area": self.area,
            "peak_score": round(self.peak_score, 6),
        }


@dataclass(slots=True)
class InspectionResult:
    decision: str
    severity: str
    anomaly_score: float
    threshold: float
    latency_ms: float
    quality: QualityReport
    regions: list[DefectRegion]
    heatmap: np.ndarray | None = None
    overlay: np.ndarray | None = None

    def to_dict(self, include_images: bool = False) -> dict[str, Any]:
        payload = {
            "decision": self.decision,
            "severity": self.severity,
            "anomaly_score": round(self.anomaly_score, 6),
            "threshold": round(self.threshold, 6),
            "latency_ms": round(self.latency_ms, 3),
            "quality": self.quality.to_dict(),
            "regions": [region.to_dict() for region in self.regions],
        }
        if include_images:
            payload["heatmap"] = self.heatmap
            payload["overlay"] = self.overlay
        return payload
