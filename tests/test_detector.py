from pathlib import Path

from visionguard.config import load_config
from visionguard.data import list_images, load_rgb
from visionguard.inference import InspectionService
from visionguard.models import PatchCoreDetector
from visionguard.synthetic import generate_synthetic_dataset


def test_detector_fit_save_load_and_predict(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    generate_synthetic_dataset(data_dir)
    config = load_config(Path(__file__).parents[1] / "configs" / "test.yaml")
    training_paths = list_images(data_dir / "train" / "normal")[:8]
    detector = PatchCoreDetector(config.model, device="cpu")
    summary = detector.fit([load_rgb(path) for path in training_paths])
    assert summary["memory_patches"] > 0
    assert detector.threshold is not None

    artifact = tmp_path / "model.pt"
    detector.save(artifact)
    loaded = PatchCoreDetector.load(artifact, device="cpu")
    service = InspectionService(loaded, config)
    result = service.inspect(load_rgb(list_images(data_dir / "test" / "anomaly")[0]))
    assert result.heatmap is not None
    assert result.heatmap.shape == (192, 192)
    assert result.overlay is not None
    assert result.anomaly_score >= 0.0
