# VisionGuard

Production-oriented industrial visual anomaly detection for normal-only training, defect localisation, image-quality validation, cost-aware threshold calibration, API serving, and operator review.

## What is implemented

- PatchCore-style multi-scale patch embeddings
- ResNet-18 feature extractor for real experiments
- Tiny CNN mode for fast offline tests
- Random or greedy memory-bank coreset selection
- Normal-only threshold calibration
- Image-quality gate for exposure, contrast, blur, and invalid frames
- Pixel anomaly map, connected defect regions, and visual overlay
- Accept / inspect / reject / bad-image decisions
- Business-cost-aware threshold selection
- Folder evaluation with AUROC, AUPRC, recall, precision, and false-reject rate
- FastAPI service and optional Streamlit dashboard
- Synthetic industrial-part dataset generator
- Docker, CI, model-card template, and automated tests

This is the first working product slice. PaDiM, EfficientAD, high-resolution tiled inference, drift dashboards, feedback storage, ONNX/OpenVINO export, and MVTec experiment pipelines belong in the next milestones.

## Architecture

```text
Normal training images
        │
        ▼
Image preprocessing ──► Multi-scale CNN patch features
                              │
                              ▼
                     Representative memory bank
                              │
Test image ──► quality gate ──► nearest-patch anomaly scoring
                              │
                              ▼
                  heatmap + regions + decision
                              │
                FastAPI / Streamlit / evaluation
```

## Quick start

Create an environment and install the package:

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ui]"
```

Generate a local demonstration dataset:

```bash
visionguard generate-synthetic --output data/synthetic
```

Train the fast offline demonstration model:

```bash
visionguard train \
  --config configs/test.yaml \
  --normal-dir data/synthetic/train/normal \
  --output artifacts/demo.pt
```

Evaluate it:

```bash
visionguard evaluate \
  --config configs/test.yaml \
  --model artifacts/demo.pt \
  --normal-dir data/synthetic/test/normal \
  --anomaly-dir data/synthetic/test/anomaly
```

Create one prediction and save an overlay:

```bash
visionguard predict \
  --config configs/test.yaml \
  --model artifacts/demo.pt \
  --image data/synthetic/test/anomaly/anomaly_000.png \
  --overlay reports/demo_overlay.png
```

Calibrate the operating threshold using business costs:

```bash
visionguard calibrate \
  --config configs/test.yaml \
  --model artifacts/demo.pt \
  --normal-dir data/synthetic/test/normal \
  --anomaly-dir data/synthetic/test/anomaly \
  --false-accept-cost 10 \
  --false-reject-cost 2 \
  --minimum-recall 0.98
```

A false accept is a defective product allowed through. A false reject is a normal product removed from production.

## Run the API

```bash
VISIONGUARD_MODEL_PATH=artifacts/demo.pt \
VISIONGUARD_CONFIG_PATH=configs/test.yaml \
uvicorn visionguard.api.main:app --reload
```

Open the generated API documentation at `http://localhost:8000/docs`.

Example request:

```bash
curl -X POST \
  "http://localhost:8000/predict?include_images=false" \
  -F "image=@data/synthetic/test/anomaly/anomaly_000.png"
```

## Run the dashboard

```bash
VISIONGUARD_MODEL_PATH=artifacts/demo.pt \
VISIONGUARD_CONFIG_PATH=configs/test.yaml \
streamlit run dashboard/app.py
```

## Use ResNet-18 for a real dataset

`configs/mvp.yaml` uses ImageNet-pretrained ResNet-18 features and a larger input resolution. The pretrained weights are downloaded by torchvision on first use.

Expected directory:

```text
data/my_product/
├── train/
│   └── normal/
├── validation/
│   ├── normal/
│   └── anomaly/
└── test/
    ├── normal/
    └── anomaly/
```

Train only with normal images:

```bash
visionguard train \
  --config configs/mvp.yaml \
  --normal-dir data/my_product/train/normal \
  --output artifacts/my_product_patchcore.pt
```

Never calibrate a final production threshold on the test set. Use a separate validation set, then report final metrics once on untouched test data.

## API response

```json
{
  "decision": "reject",
  "severity": "high",
  "anomaly_score": 0.1842,
  "threshold": 0.1095,
  "latency_ms": 43.8,
  "quality": {
    "valid": true,
    "brightness": 91.2,
    "contrast": 46.1,
    "sharpness": 218.7,
    "dark_fraction": 0.0,
    "bright_fraction": 0.0,
    "reasons": []
  },
  "regions": [
    {
      "x": 42,
      "y": 77,
      "width": 83,
      "height": 21,
      "area": 917,
      "peak_score": 0.2031
    }
  ],
  "heatmap_png_base64": null,
  "overlay_png_base64": null
}
```

## Tests and linting

```bash
pytest
ruff check src tests
```

## Docker

Place a trained artifact at `artifacts/patchcore.pt`, then run:

```bash
docker compose up --build
```

## Important limitations

- The built-in synthetic dataset validates the software flow; it is not evidence of industrial accuracy.
- The current memory update is offline only. Unreviewed production samples must never be added automatically as normal data.
- Thresholds are camera-, product-, and line-specific.
- The current implementation resizes a full frame. Tiny-defect production work should add ROI alignment and overlapping tiled inference.
- Factory deployment requires validation against real defect samples, lighting changes, camera movement, throughput targets, and false-accept risk.

## Next implementation milestones

1. MVTec AD dataset adapter and reproducible category experiments
2. PaDiM baseline and EfficientAD low-latency model
3. Overlapping tiled inference for high-resolution images
4. PostgreSQL inspection and operator-feedback store
5. Drift monitoring for image statistics, embeddings, and score distributions
6. ONNX/OpenVINO export and CPU latency benchmark
7. React inspection dashboard and authentication
8. DVC dataset pipeline and MLflow experiment registry
