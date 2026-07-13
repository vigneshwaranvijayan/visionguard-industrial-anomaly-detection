from __future__ import annotations

import numpy as np
from PIL import Image

from visionguard.config import QualityConfig
from visionguard.types import QualityReport


def _to_grayscale(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32)


def _laplacian_variance(gray: np.ndarray) -> float:
    padded = np.pad(gray, 1, mode="reflect")
    laplacian = (
        -4.0 * padded[1:-1, 1:-1]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
    )
    return float(np.var(laplacian))


def assess_image_quality(image: Image.Image, config: QualityConfig) -> QualityReport:
    gray = _to_grayscale(image)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = _laplacian_variance(gray)
    dark_fraction = float((gray <= 10).mean())
    bright_fraction = float((gray >= 245).mean())

    reasons: list[str] = []
    if brightness < config.min_brightness:
        reasons.append("underexposed")
    if brightness > config.max_brightness:
        reasons.append("overexposed")
    if contrast < config.min_contrast:
        reasons.append("low_contrast")
    if sharpness < config.min_sharpness:
        reasons.append("blurred")
    if dark_fraction > config.max_dark_fraction:
        reasons.append("mostly_dark")
    if bright_fraction > config.max_bright_fraction:
        reasons.append("mostly_bright")

    return QualityReport(
        valid=not reasons,
        brightness=brightness,
        contrast=contrast,
        sharpness=sharpness,
        dark_fraction=dark_fraction,
        bright_fraction=bright_fraction,
        reasons=reasons,
    )
