"""Compute 95% Wilson confidence intervals from reports/final_eval/test_results.json.

Reads ONLY reports/final_eval/test_results.json (never data/test.csv) and writes
reports/final_eval/confidence_intervals.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "reports" / "final_eval" / "test_results.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "final_eval" / "confidence_intervals.json"


def wilson_interval(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Compute (point_estimate, low, high) using the Wilson score interval."""
    if trials <= 0:
        raise ValueError("trials must be a positive integer.")
    if successes < 0 or successes > trials:
        raise ValueError(f"successes ({successes}) must be in [0, {trials}].")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence ({confidence}) must be in (0, 1).")

    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p_hat = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p_hat + z2 / (2.0 * trials)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat) / trials) + (z2 / (4.0 * trials * trials)))) / denom

    low = 0.0 if successes == 0 else max(0.0, center - margin)
    high = 1.0 if successes == trials else min(1.0, center + margin)
    return p_hat, low, high


def _metric_ci_entry(successes: int, trials: int) -> dict[str, Any]:
    point, low, high = wilson_interval(successes, trials)
    return {
        "successes": int(successes),
        "trials": int(trials),
        "point_estimate": round(point, 4),
        "wilson_low": round(low, 4),
        "wilson_high": round(high, 4),
    }


def compute_slice_confidence_intervals(overall: dict[str, Any]) -> dict[str, Any]:
    """Compute Wilson 95% CIs for precision, recall (TPR), FPR, and TNR from saved counts."""
    tp = int(overall["tp"])
    fp = int(overall["fp"])
    tn = int(overall["tn"])
    fn = int(overall["fn"])

    tpr_ci = _metric_ci_entry(tp, tp + fn)
    tnr_ci = _metric_ci_entry(tn, tn + fp)
    balanced_accuracy = round((tpr_ci["point_estimate"] + tnr_ci["point_estimate"]) / 2.0, 4)

    return {
        "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": tp + fp + tn + fn},
        "metrics": {
            "precision": _metric_ci_entry(tp, tp + fp),
            "recall_tpr": tpr_ci,
            "fpr": _metric_ci_entry(fp, tn + fp),
            "tnr": tnr_ci,
        },
        "balanced_accuracy_point_estimate": overall.get("balanced_accuracy", balanced_accuracy),
    }


def build_confidence_intervals(results: dict[str, Any]) -> dict[str, Any]:
    """Build Wilson CI report for with- and without-near-duplicate overall slices."""
    pipeline_res = results["full_pipeline_results"]
    return {
        "confidence_level": 0.95,
        "method": "Wilson score interval",
        "with_near_duplicates": compute_slice_confidence_intervals(
            pipeline_res["with_near_duplicates"]["overall"]
        ),
        "without_near_duplicates": compute_slice_confidence_intervals(
            pipeline_res["without_near_duplicates"]["overall"]
        ),
    }


def print_wilson_table(ci_report: dict[str, Any]) -> None:
    """Print metric, point estimate, Wilson low, and Wilson high table."""
    print("\n=== Final Pipeline Overall Metrics with 95% Wilson Confidence Intervals ===")
    header = f"{'Slice':24s} {'Metric':18s} {'k/n':>11s} {'Point':>8s} {'Low':>8s} {'High':>8s}"
    print(header)
    print("-" * len(header))

    labels = {
        "precision": "Precision",
        "recall_tpr": "Recall (TPR)",
        "fpr": "FPR",
        "tnr": "TNR (Specificity)",
    }

    for slice_key, slice_title in (
        ("with_near_duplicates", "With near-dups (n=410)"),
        ("without_near_duplicates", "No near-dups (n=330)"),
    ):
        slice_data = ci_report[slice_key]
        for metric_key in ("precision", "recall_tpr", "fpr", "tnr"):
            m = slice_data["metrics"][metric_key]
            kn = f"{m['successes']}/{m['trials']}"
            print(
                f"{slice_title:24s} {labels[metric_key]:18s} {kn:>11s} "
                f"{m['point_estimate']:8.4f} {m['wilson_low']:8.4f} {m['wilson_high']:8.4f}"
            )
        bal = slice_data["balanced_accuracy_point_estimate"]
        print(
            f"{slice_title:24s} {'Balanced Acc*':18s} {'(TPR+TNR)/2':>11s} "
            f"{bal:8.4f} {'—':>8s} {'—':>8s}"
        )


def main() -> None:
    if not DEFAULT_RESULTS_PATH.exists():
        raise FileNotFoundError(f"Results JSON not found at '{DEFAULT_RESULTS_PATH}'.")
    results = json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8"))
    ci_report = build_confidence_intervals(results)

    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(ci_report, indent=2), encoding="utf-8")
    print(f"Wrote {DEFAULT_OUTPUT_PATH}")
    print_wilson_table(ci_report)


if __name__ == "__main__":
    main()
