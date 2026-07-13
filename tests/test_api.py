from pathlib import Path

from fastapi.testclient import TestClient

from visionguard.api.main import create_app
from visionguard.config import load_config
from visionguard.data import list_images, load_rgb
from visionguard.models import PatchCoreDetector
from visionguard.synthetic import generate_synthetic_dataset


def test_api_health_and_prediction(tmp_path: Path) -> None:
    project_root = Path(__file__).parents[1]
    config_path = project_root / "configs" / "test.yaml"
    config = load_config(config_path)
    data_dir = tmp_path / "data"
    generate_synthetic_dataset(data_dir)
    detector = PatchCoreDetector(config.model, device="cpu")
    detector.fit([load_rgb(path) for path in list_images(data_dir / "train" / "normal")[:6]])
    model_path = tmp_path / "model.pt"
    detector.save(model_path)

    app = create_app(model_path=model_path, config_path=config_path)
    sample = list_images(data_dir / "test" / "anomaly")[0]
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        with sample.open("rb") as stream:
            response = client.post(
                "/predict?include_images=false",
                files={"image": (sample.name, stream, "image/png")},
            )
        assert response.status_code == 200
        body = response.json()
        assert body["decision"] in {"accept", "inspect", "reject", "bad_image"}
        assert "quality" in body
