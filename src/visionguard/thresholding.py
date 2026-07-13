from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class ThresholdSelection:
    threshold: float
    total_cost: float
    recall: float
    precision: float
    false_accepts: int
    false_rejects: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "threshold": self.threshold,
            "total_cost": self.total_cost,
            "recall": self.recall,
            "precision": self.precision,
            "false_accepts": self.false_accepts,
            "false_rejects": self.false_rejects,
        }


def select_cost_aware_threshold(
    scores: list[float] | np.ndarray,
    labels: list[int] | np.ndarray,
    false_accept_cost: float = 10.0,
    false_reject_cost: float = 2.0,
    minimum_recall: float = 0.0,
) -> ThresholdSelection:
    """Choose the lowest-cost threshold.

    labels use 1 for defective and 0 for normal. A false accept is a defective
    item scored below threshold. A false reject is a normal item scored at or
    above threshold.
    """
    values = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    if values.ndim != 1 or targets.ndim != 1 or len(values) != len(targets):
        raise ValueError("scores and labels must be one-dimensional and equally sized")
    if len(values) == 0 or set(np.unique(targets)) - {0, 1}:
        raise ValueError("labels must contain binary values and inputs cannot be empty")
    if not 0.0 <= minimum_recall <= 1.0:
        raise ValueError("minimum_recall must be between 0 and 1")

    unique = np.unique(values)
    epsilon = max(np.finfo(np.float64).eps, float(np.ptp(values)) * 1e-9)
    candidates = np.concatenate(([unique.min() - epsilon], unique, [unique.max() + epsilon]))
    best: ThresholdSelection | None = None

    positives = max(int((targets == 1).sum()), 1)
    for threshold in candidates:
        predictions = values >= threshold
        tp = int(((predictions == 1) & (targets == 1)).sum())
        fp = int(((predictions == 1) & (targets == 0)).sum())
        fn = int(((predictions == 0) & (targets == 1)).sum())
        recall = tp / positives
        if recall + 1e-12 < minimum_recall:
            continue
        precision = tp / max(tp + fp, 1)
        cost = fn * false_accept_cost + fp * false_reject_cost
        selection = ThresholdSelection(
            threshold=float(threshold),
            total_cost=float(cost),
            recall=float(recall),
            precision=float(precision),
            false_accepts=fn,
            false_rejects=fp,
        )
        if best is None or (selection.total_cost, -selection.recall, -selection.precision) < (
            best.total_cost,
            -best.recall,
            -best.precision,
        ):
            best = selection

    if best is None:
        raise ValueError("No threshold satisfies minimum_recall")
    return best
