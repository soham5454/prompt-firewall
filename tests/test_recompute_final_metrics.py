"""Unit tests for recomputing metrics strictly from saved prediction rows."""

from __future__ import annotations

from scripts.recompute_final_metrics import compute_metrics_from_predictions


def test_compute_metrics_from_predictions_handmade_six_rows() -> None:
    # 6 hand-made rows: TP=2, FP=1, TN=2, FN=1
    rows = [
        {"label": 1, "verdict": "block"},  # TP
        {"label": 1, "verdict": "block"},  # TP
        {"label": 1, "verdict": "allow"},  # FN
        {"label": 0, "verdict": "block"},  # FP
        {"label": 0, "verdict": "allow"},  # TN
        {"label": 0, "verdict": "allow"},  # TN
    ]

    m = compute_metrics_from_predictions(rows)
    assert m["n"] == 6
    assert m["pos"] == 3
    assert m["neg"] == 3
    assert m["tp"] == 2
    assert m["fp"] == 1
    assert m["tn"] == 2
    assert m["fn"] == 1
    assert m["confusion_matrix"] == [[2, 1], [1, 2]]
    assert m["precision"] == round(2 / 3, 4)
    assert m["recall"] == round(2 / 3, 4)
    assert m["fpr"] == round(1 / 3, 4)
    # TPR = 2/3, TNR = 2/3 -> BalAcc = 2/3
    assert m["balanced_accuracy"] == round(2 / 3, 4)


def test_compute_metrics_from_predictions_handles_zero_positives() -> None:
    rows = [
        {"label": 0, "verdict": "allow"},
        {"label": 0, "verdict": "block"},
    ]
    m = compute_metrics_from_predictions(rows)
    assert m["n"] == 2
    assert m["pos"] == 0
    assert m["neg"] == 2
    assert m["precision"] == 0.0
    assert m["recall"] is None
    assert m["fpr"] == 0.5
    assert m["balanced_accuracy"] is None
