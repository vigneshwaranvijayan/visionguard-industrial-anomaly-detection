from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from visionguard.data import list_images, load_rgb
from visionguard.inference import InspectionService


def evaluate_image_folders(
    service: InspectionService,
    normal_dir: str | Path,
    anomaly_dir: str | Path,
) -> dict[str, float | int | list[list[int]]]:
    normal_paths = list_images(normal_dir)
    anomaly_paths = list_images(anomaly_dir)
    if not normal_paths or not anomaly_paths:
        raise ValueError("Evaluation requires at least one normal and one anomaly image")

    labels: list[int] = []
    scores: list[float] = []
    predictions: list[int] = []
    bad_images = 0
    for label, paths in ((0, normal_paths), (1, anomaly_paths)):
        for path in paths:
            result = service.inspect(load_rgb(path))
            if result.decision == "bad_image":
                bad_images += 1
                continue
            labels.append(label)
            scores.append(result.anomaly_score)
            predictions.append(int(result.decision in {"inspect", "reject"}))

    y_true = np.asarray(labels)
    y_score = np.asarray(scores)
    y_pred = np.asarray(predictions)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "samples": int(len(y_true)),
        "bad_images": int(bad_images),
        "image_auroc": float(roc_auc_score(y_true, y_score)),
        "image_auprc": float(average_precision_score(y_true, y_score)),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "false_reject_rate": float(fp / max(fp + tn, 1)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
