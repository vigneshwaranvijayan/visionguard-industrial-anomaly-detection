from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image, ImageDraw

from visionguard.types import DefectRegion


def robust_normalise_heatmap(heatmap: np.ndarray, threshold: float) -> np.ndarray:
    low = float(np.percentile(heatmap, 5))
    high = max(float(np.percentile(heatmap, 99.5)), threshold, low + 1e-8)
    return np.clip((heatmap - low) / (high - low), 0.0, 1.0).astype(np.float32)


def binary_regions(
    heatmap: np.ndarray,
    mask_threshold: float,
    min_area: int = 12,
    max_regions: int = 10,
) -> list[DefectRegion]:
    mask = heatmap >= mask_threshold
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    regions: list[DefectRegion] = []
    neighbours = ((1, 0), (-1, 0), (0, 1), (0, -1))

    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue
            queue: deque[tuple[int, int]] = deque([(x, y)])
            visited[y, x] = True
            xs: list[int] = []
            ys: list[int] = []
            peak = float(heatmap[y, x])
            while queue:
                current_x, current_y = queue.popleft()
                xs.append(current_x)
                ys.append(current_y)
                peak = max(peak, float(heatmap[current_y, current_x]))
                for dx, dy in neighbours:
                    nx, ny = current_x + dx, current_y + dy
                    valid_neighbour = (
                        0 <= nx < width
                        and 0 <= ny < height
                        and mask[ny, nx]
                        and not visited[ny, nx]
                    )
                    if valid_neighbour:
                        visited[ny, nx] = True
                        queue.append((nx, ny))
            if len(xs) >= min_area:
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                regions.append(
                    DefectRegion(
                        x=x0,
                        y=y0,
                        width=x1 - x0 + 1,
                        height=y1 - y0 + 1,
                        area=len(xs),
                        peak_score=peak,
                    )
                )
    regions.sort(key=lambda region: (region.area, region.peak_score), reverse=True)
    return regions[:max_regions]


def create_overlay(
    image: Image.Image,
    normalised_heatmap: np.ndarray,
    regions: list[DefectRegion],
) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    heat = np.zeros_like(rgb)
    heat[..., 0] = normalised_heatmap * 255.0
    heat[..., 1] = np.clip(1.0 - np.abs(normalised_heatmap - 0.5) * 2.0, 0.0, 1.0) * 120.0
    alpha = (normalised_heatmap[..., None] * 0.55).astype(np.float32)
    overlay = rgb * (1.0 - alpha) + heat * alpha
    output = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(output)
    for region in regions:
        draw.rectangle(
            [region.x, region.y, region.x + region.width - 1, region.y + region.height - 1],
            outline=(255, 255, 0),
            width=2,
        )
    return np.asarray(output)
