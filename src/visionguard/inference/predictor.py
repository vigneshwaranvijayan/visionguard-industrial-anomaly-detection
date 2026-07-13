from __future__ import annotations

import time

from PIL import Image

from visionguard.config import AppConfig
from visionguard.inference.postprocessing import (
    binary_regions,
    create_overlay,
    robust_normalise_heatmap,
)
from visionguard.models import PatchCoreDetector
from visionguard.monitoring import assess_image_quality
from visionguard.types import InspectionResult


class InspectionService:
    def __init__(self, detector: PatchCoreDetector, config: AppConfig) -> None:
        if not detector.is_fitted:
            raise ValueError("InspectionService requires a fitted detector")
        self.detector = detector
        self.config = config

    def inspect(self, image: Image.Image) -> InspectionResult:
        started = time.perf_counter()
        image = image.convert("RGB")
        quality = assess_image_quality(image, self.config.quality)
        threshold = float(self.detector.threshold)

        if not quality.valid:
            return InspectionResult(
                decision="bad_image",
                severity="unknown",
                anomaly_score=0.0,
                threshold=threshold,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                quality=quality,
                regions=[],
            )

        score, heatmap = self.detector.predict(image)
        inspect_threshold = threshold * self.config.decision.inspect_multiplier
        reject_threshold = threshold * self.config.decision.reject_multiplier
        if score >= reject_threshold:
            decision = "reject"
            severity = "high"
        elif score >= inspect_threshold:
            decision = "inspect"
            severity = "medium"
        else:
            decision = "accept"
            severity = "none"

        mask_threshold = threshold * self.config.decision.mask_multiplier
        regions = binary_regions(heatmap, mask_threshold=mask_threshold)
        normalised_heatmap = robust_normalise_heatmap(heatmap, threshold=mask_threshold)
        overlay = create_overlay(image, normalised_heatmap, regions)
        return InspectionResult(
            decision=decision,
            severity=severity,
            anomaly_score=score,
            threshold=threshold,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            quality=quality,
            regions=regions,
            heatmap=normalised_heatmap,
            overlay=overlay,
        )
