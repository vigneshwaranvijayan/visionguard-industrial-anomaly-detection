from PIL import Image

from visionguard.config import QualityConfig
from visionguard.monitoring import assess_image_quality


def test_uniform_dark_image_is_rejected() -> None:
    image = Image.new("RGB", (64, 64), (0, 0, 0))
    report = assess_image_quality(image, QualityConfig())
    assert not report.valid
    assert "underexposed" in report.reasons
    assert "mostly_dark" in report.reasons
