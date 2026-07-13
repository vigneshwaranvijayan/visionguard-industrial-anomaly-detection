.PHONY: install test lint demo-data train-demo evaluate-demo api dashboard docker-build

install:
	python -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

demo-data:
	visionguard generate-synthetic --output data/synthetic

train-demo:
	visionguard train --config configs/test.yaml --normal-dir data/synthetic/train/normal --output artifacts/demo.pt

evaluate-demo:
	visionguard evaluate --config configs/test.yaml --model artifacts/demo.pt --normal-dir data/synthetic/test/normal --anomaly-dir data/synthetic/test/anomaly

api:
	VISIONGUARD_MODEL_PATH=artifacts/demo.pt VISIONGUARD_CONFIG_PATH=configs/test.yaml uvicorn visionguard.api.main:app --reload

dashboard:
	VISIONGUARD_MODEL_PATH=artifacts/demo.pt VISIONGUARD_CONFIG_PATH=configs/test.yaml streamlit run dashboard/app.py

docker-build:
	docker build -t visionguard:latest .
