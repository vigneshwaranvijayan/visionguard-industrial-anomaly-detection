from visionguard.thresholding import select_cost_aware_threshold


def test_cost_aware_threshold_prefers_not_missing_defects() -> None:
    selection = select_cost_aware_threshold(
        scores=[0.1, 0.2, 0.3, 0.8, 0.9],
        labels=[0, 0, 0, 1, 1],
        false_accept_cost=20.0,
        false_reject_cost=1.0,
        minimum_recall=1.0,
    )
    assert selection.recall == 1.0
    assert selection.false_accepts == 0
    assert 0.3 < selection.threshold <= 0.8
