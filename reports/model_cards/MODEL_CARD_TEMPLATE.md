# VisionGuard Model Card

## Model details

- Artifact version:
- Backbone:
- Dataset category:
- Training date:
- Commit SHA:

## Intended use

Normal-only industrial visual inspection for the product and camera setup represented by the training data.

## Out-of-scope use

- Safety-critical autonomous rejection without factory validation
- Product categories not represented by normal training images
- Images failing the configured quality gate

## Training data

Document image counts, capture conditions, product variants, exclusions, and dataset version.

## Evaluation

Report image AUROC, AUPRC, recall, false-reject rate, pixel metrics, p95 latency, and robustness tests.

## Operating threshold

Document calibration data, false-accept cost, false-reject cost, minimum recall, and selected threshold.

## Limitations and known failures

Add an error gallery covering false positives, false negatives, lighting drift, blur, alignment, and tiny defects.
