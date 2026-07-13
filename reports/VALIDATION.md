# Validation Record

Validated on 13 July 2026 with Python 3.13 and CPU-only PyTorch.

## Automated tests

```text
4 passed
```

Covered:

- Image-quality rejection
- Cost-aware threshold selection
- Detector fit, save, load, prediction, heatmap, and overlay
- FastAPI health and multipart image prediction

## End-to-end synthetic smoke run

The bundled generator created 24 normal training images, 8 normal test images, and 12 anomalous test images. Using `configs/test.yaml`, the offline deterministic feature mode produced:

```json
{
  "image_auroc": 0.84375,
  "image_auprc": 0.9235796882855708,
  "precision": 1.0,
  "recall": 0.75,
  "false_reject_rate": 0.0
}
```

A cost-aware calibration constrained to full recall selected a lower threshold and produced zero false accepts with six false rejects on this tiny synthetic validation sample. This result is included only to validate the software and threshold trade-off; it is not an industrial performance claim.
