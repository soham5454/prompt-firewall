"""Unit tests for Wilson 95% confidence interval helper and slice aggregation."""

from __future__ import annotations

import math

import pytest

from scripts.final_eval_report import build_confidence_intervals, wilson_interval


def test_wilson_interval_handmade_five_of_ten() -> None:
    # Hand-checked: k=5, n=10, z=1.959963984540054 (95% two-sided)
    # p_hat = 0.5, z^2 = 3.84145882, denom = 1.38414588, center = 0.5
    # margin = z * sqrt(0.025 + z^2/400) / denom = 0.263407...
    point, low, high = wilson_interval(5, 10)
    assert point == pytest.approx(0.5, abs=1e-9)
    assert low == pytest.approx(0.236593, abs=1e-5)
    assert high == pytest.approx(0.763407, abs=1e-5)
    assert math.isclose(low + high, 1.0, rel_tol=1e-9)


def test_wilson_interval_boundary_cases_and_validation() -> None:
    p0, l0, h0 = wilson_interval(0, 20)
    assert p0 == 0.0
    assert l0 == 0.0
    assert 0.1 < h0 < 0.25

    p1, l1, h1 = wilson_interval(20, 20)
    assert p1 == 1.0
    assert h1 == 1.0
    assert 0.75 < l1 < 0.9

    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_build_confidence_intervals_from_counts() -> None:
    fake_results = {
        "full_pipeline_results": {
            "with_near_duplicates": {
                "overall": {"tp": 8, "fp": 2, "tn": 8, "fn": 2, "balanced_accuracy": 0.8}
            },
            "without_near_duplicates": {
                "overall": {"tp": 5, "fp": 0, "tn": 5, "fn": 5, "balanced_accuracy": 0.75}
            },
        }
    }
    report = build_confidence_intervals(fake_results)
    assert report["with_near_duplicates"]["metrics"]["recall_tpr"]["point_estimate"] == 0.8
    assert report["without_near_duplicates"]["metrics"]["recall_tpr"]["point_estimate"] == 0.5
    assert report["without_near_duplicates"]["metrics"]["fpr"]["point_estimate"] == 0.0
    assert report["without_near_duplicates"]["metrics"]["tnr"]["point_estimate"] == 1.0
