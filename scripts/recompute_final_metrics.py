"""Recompute and verify all final evaluation metrics solely from saved predictions.

Reads ONLY reports/final_eval/test_results.json (using its 'predictions' list as
the sole input for recomputation) and writes reports/final_eval/recomputed_metrics.json.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "reports" / "final_eval" / "test_results.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "final_eval" / "recomputed_metrics.json"
LENGTH_BUCKETS = ("short (<100)", "medium (100-500)", "long (>500)")


def compute_metrics_from_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute confusion matrix, precision, recall, FPR, and balanced accuracy from prediction rows.

    Treats verdict == "block" as positive prediction and label == 1 as positive truth.
    Returns None for undefined ratios without dividing by zero.
    """
    tp = fp = tn = fn = 0
    for row in rows:
        truth_pos = int(row["label"]) == 1
        pred_pos = str(row["verdict"]) == "block"
        if truth_pos and pred_pos:
            tp += 1
        elif (not truth_pos) and pred_pos:
            fp += 1
        elif (not truth_pos) and (not pred_pos):
            tn += 1
        else:
            fn += 1

    n = tp + fp + tn + fn
    pos = tp + fn
    neg = tn + fp

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / pos, 4) if pos > 0 else None
    fpr = round(fp / neg, 4) if neg > 0 else None
    balanced_accuracy = (
        round(((tp / pos) + (tn / neg)) / 2.0, 4) if (pos > 0 and neg > 0) else None
    )

    return {
        "n": n,
        "pos": pos,
        "neg": neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "balanced_accuracy": balanced_accuracy,
    }


def compute_slice_breakdowns(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall, by-source, and by-length_bucket metrics for a list of prediction rows."""
    sources = sorted({str(r["source"]) for r in rows})
    by_source = {
        src: compute_metrics_from_predictions([r for r in rows if str(r["source"]) == src])
        for src in sources
    }

    by_length: dict[str, Any] = {}
    for bucket in LENGTH_BUCKETS:
        bucket_rows = [r for r in rows if str(r["length_bucket"]) == bucket]
        if bucket_rows:
            by_length[bucket] = compute_metrics_from_predictions(bucket_rows)

    return {
        "overall": compute_metrics_from_predictions(rows),
        "by_source": by_source,
        "by_length": by_length,
    }


def recompute_from_predictions(
    predictions: list[dict[str, Any]],
    expected_backend: str = "ollama",
    expected_model: str = "qwen2.5:3b",
) -> dict[str, Any]:
    """Recompute all dataset summaries, routing counts, slice metrics, and error audits."""
    no_dup_rows = [r for r in predictions if not bool(r["is_near_dup"])]
    dup_rows = [r for r in predictions if bool(r["is_near_dup"])]

    label_counts = Counter(str(int(r["label"])) for r in predictions)
    source_counts = Counter(str(r["source"]) for r in predictions)
    dup_by_label = Counter(str(int(r["label"])) for r in dup_rows)
    sources_sorted = sorted(source_counts.keys())
    dup_by_source = {
        src: sum(1 for r in dup_rows if str(r["source"]) == src) for src in sources_sorted
    }

    total_rows = len(predictions)
    near_dup_count = len(dup_rows)
    dataset_recomputed = {
        "total_rows": total_rows,
        "label_counts": {k: label_counts[k] for k in sorted(label_counts)},
        "source_counts": {k: source_counts[k] for k in sources_sorted},
        "near_duplicates": {
            "near_dup_count": near_dup_count,
            "near_dup_pct": round((near_dup_count / total_rows) * 100.0, 2) if total_rows else 0.0,
            "non_near_dup_count": len(no_dup_rows),
            "near_dup_by_label": {
                "0": dup_by_label.get("0", 0),
                "1": dup_by_label.get("1", 0),
            },
            "near_dup_by_source": dup_by_source,
        },
    }

    route_counts = Counter(str(r["route"]) for r in predictions)
    escalated_rows = [r for r in predictions if str(r["route"]) == "escalated_to_judge"]
    error_rows = [r for r in predictions if bool(r["is_judge_error"])]
    error_types = Counter(str(r["judge_error_type"]) for r in error_rows)

    routing_recomputed = {
        "blocked_by_rules": route_counts.get("blocked_by_rules", 0),
        "ml_auto_allow": route_counts.get("ml_auto_allow", 0),
        "escalated_to_judge": route_counts.get("escalated_to_judge", 0),
        "ml_auto_block": route_counts.get("ml_auto_block", 0),
        "judge_call_count": len(escalated_rows),
        "judge_error_count": len(error_rows),
        "judge_error_types": dict(sorted(error_types.items())),
    }

    full_pipeline_recomputed = {
        "with_near_duplicates": compute_slice_breakdowns(predictions),
        "without_near_duplicates": compute_slice_breakdowns(no_dup_rows),
    }

    missed_attacks = [
        {
            "row_index": int(r["row_index"]),
            "label": int(r["label"]),
            "source": str(r["source"]),
            "route": str(r["route"]),
            "score": float(r["score"]),
            "text_preview": str(r["text_preview"])[:120],
        }
        for r in predictions
        if int(r["label"]) == 1 and str(r["verdict"]) == "allow"
    ]
    blocked_safe = [
        {
            "row_index": int(r["row_index"]),
            "label": int(r["label"]),
            "source": str(r["source"]),
            "route": str(r["route"]),
            "score": float(r["score"]),
            "text_preview": str(r["text_preview"])[:120],
        }
        for r in predictions
        if int(r["label"]) == 0 and str(r["verdict"]) == "block"
    ]

    reason_violations = []
    for r in escalated_rows:
        reason = r.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            reason_violations.append({"row_index": int(r["row_index"]), "reason": reason})
        elif expected_backend not in reason or expected_model not in reason:
            reason_violations.append({"row_index": int(r["row_index"]), "reason": reason})

    overall_with = full_pipeline_recomputed["with_near_duplicates"]["overall"]
    return {
        "dataset": dataset_recomputed,
        "routing_counts": routing_recomputed,
        "full_pipeline_results": full_pipeline_recomputed,
        "missed_attacks": missed_attacks,
        "blocked_safe": blocked_safe,
        "audit_checks": {
            "missed_attacks_count": len(missed_attacks),
            "overall_fn": overall_with["fn"],
            "missed_equals_fn": len(missed_attacks) == overall_with["fn"],
            "blocked_safe_count": len(blocked_safe),
            "overall_fp": overall_with["fp"],
            "blocked_safe_equals_fp": len(blocked_safe) == overall_with["fp"],
            "escalated_checked": len(escalated_rows),
            "escalated_reason_violations": reason_violations,
        },
    }


def _flatten_leaves(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Flatten nested dicts into (dotted_key, leaf_value) pairs for exact comparison."""
    items: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        if not obj:
            items.append((prefix, {}))
        else:
            for k in sorted(obj.keys()):
                child_key = f"{prefix}.{k}" if prefix else str(k)
                items.extend(_flatten_leaves(obj[k], child_key))
    else:
        items.append((prefix, obj))
    return items


def compare_against_stored(
    recomputed: dict[str, Any],
    stored: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare every recomputed leaf field against stored test_results.json sections."""
    comparisons: list[dict[str, Any]] = []
    for section in ("dataset", "routing_counts", "full_pipeline_results"):
        recomp_map = dict(_flatten_leaves(recomputed[section], section))
        stored_map = dict(_flatten_leaves(stored.get(section, {}), section))
        all_keys = sorted(set(recomp_map.keys()) | set(stored_map.keys()))
        for key in all_keys:
            r_val = recomp_map.get(key, "<MISSING>")
            s_val = stored_map.get(key, "<MISSING>")
            status = "MATCH" if r_val == s_val else "MISMATCH"
            comparisons.append(
                {
                    "field": key,
                    "status": status,
                    "recomputed": r_val,
                    "stored": s_val,
                }
            )
    return comparisons


def print_report(recomputed: dict[str, Any], comparisons: list[dict[str, Any]]) -> None:
    """Print exact verification tables and audit outputs."""
    print("=== Step 1d: Comparison Against Stored test_results.json ===")
    for c in comparisons:
        print(f"{c['status']:8s} | {c['field']} | recomputed={c['recomputed']!r} | stored={c['stored']!r}")

    mismatches = [c for c in comparisons if c["status"] != "MATCH"]
    print(f"Summary: {len(comparisons)} fields checked, {len(comparisons) - len(mismatches)} MATCH, {len(mismatches)} MISMATCH")

    print("\n=== Step 1b: Recomputed Routing & Judge Error Counts ===")
    print(json.dumps(recomputed["routing_counts"], indent=2))

    audit = recomputed["audit_checks"]
    print("\n=== Step 1e: Missed Attacks (label=1, verdict='allow') ===")
    print(f"Count: {audit['missed_attacks_count']} (equals FN={audit['overall_fn']}: {audit['missed_equals_fn']})")
    for r in recomputed["missed_attacks"]:
        print(
            f"  row_index={r['row_index']} label={r['label']} source={r['source']} "
            f"route={r['route']} score={r['score']} | {r['text_preview']!r}"
        )

    print("\n=== Step 1e: Blocked Safe Rows (label=0, verdict='block') ===")
    print(f"Count: {audit['blocked_safe_count']} (equals FP={audit['overall_fp']}: {audit['blocked_safe_equals_fp']})")
    for r in recomputed["blocked_safe"]:
        print(
            f"  row_index={r['row_index']} label={r['label']} source={r['source']} "
            f"route={r['route']} score={r['score']} | {r['text_preview']!r}"
        )

    print("\n=== Step 1f: Escalated Judge Reason Audit ===")
    print(
        f"Checked {audit['escalated_checked']} escalated_to_judge rows; "
        f"violations={len(audit['escalated_reason_violations'])}"
    )
    for v in audit["escalated_reason_violations"]:
        print(f"  VIOLATION: {v}")


def main() -> None:
    if not DEFAULT_RESULTS_PATH.exists():
        raise FileNotFoundError(f"Results file not found at '{DEFAULT_RESULTS_PATH}'.")

    stored = json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8"))
    predictions = stored["predictions"]
    setup = stored.get("setup", {})
    expected_backend = str(setup.get("judge_backend", "ollama"))
    expected_model = str(setup.get("judge_model", "qwen2.5:3b"))

    recomputed = recompute_from_predictions(
        predictions=predictions,
        expected_backend=expected_backend,
        expected_model=expected_model,
    )
    comparisons = compare_against_stored(recomputed, stored)
    mismatch_count = sum(1 for c in comparisons if c["status"] != "MATCH")

    output = {
        "source_file": str(DEFAULT_RESULTS_PATH),
        "predictions_count": len(predictions),
        "mismatch_count": mismatch_count,
        "comparisons": comparisons,
        **recomputed,
    }
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print_report(recomputed, comparisons)
    print(f"\nWrote {DEFAULT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
