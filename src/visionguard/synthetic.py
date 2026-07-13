from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


def generate_synthetic_dataset(output_dir: str | Path, seed: int = 42) -> dict[str, int]:
    root = Path(output_dir)
    normal_dir = root / "train" / "normal"
    test_normal_dir = root / "test" / "normal"
    anomaly_dir = root / "test" / "anomaly"
    for directory in (normal_dir, test_normal_dir, anomaly_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    def make_part(index: int, anomalous: bool = False) -> Image.Image:
        image = Image.new("RGB", (192, 192), (35, 35, 40))
        draw = ImageDraw.Draw(image)
        jitter_x = rng.randint(-4, 4)
        jitter_y = rng.randint(-4, 4)
        draw.rounded_rectangle(
            (38 + jitter_x, 42 + jitter_y, 154 + jitter_x, 150 + jitter_y),
            radius=16,
            fill=(145 + rng.randint(-8, 8), 148 + rng.randint(-8, 8), 155 + rng.randint(-8, 8)),
            outline=(210, 210, 215),
            width=3,
        )
        for x, y in ((65, 68), (127, 68), (65, 124), (127, 124)):
            radius = 8
            draw.ellipse(
                (
                    x - radius + jitter_x,
                    y - radius + jitter_y,
                    x + radius + jitter_x,
                    y + radius + jitter_y,
                ),
                fill=(55, 55, 60),
                outline=(225, 225, 230),
                width=2,
            )
        if anomalous:
            kind = index % 3
            if kind == 0:
                draw.line((55, 105, 140, 85), fill=(235, 45, 45), width=5)
            elif kind == 1:
                draw.rectangle((105, 110, 135, 137), fill=(30, 30, 35))
            else:
                draw.ellipse((82, 82, 111, 112), fill=(240, 220, 80))
        return image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.0, 0.35)))

    for index in range(24):
        make_part(index).save(normal_dir / f"normal_{index:03d}.png")
    for index in range(8):
        make_part(index + 100).save(test_normal_dir / f"normal_{index:03d}.png")
    for index in range(12):
        make_part(index + 200, anomalous=True).save(anomaly_dir / f"anomaly_{index:03d}.png")

    return {"train_normal": 24, "test_normal": 8, "test_anomaly": 12}
