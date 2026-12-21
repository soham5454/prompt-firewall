"""Blind evaluation runner for external CSV datasets under ROUTING=band and ROUTING=wide.

Reads an external CSV (columns: text, label, language, category) strictly in place,
evaluates each row through the real firewall pipeline and real Ollama judge under
configured routing modes, and outputs ONLY aggregate numbers (never raw texts,
previews, or per-row predictions).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import judge as judge_module
from app import model as model_module
from app import pipeline as pipeline_module
from scripts.final_eval_report import wilson_interval

REQUIRED_COLUMNS = ("text", "label", "language", "category")
DEFAULT_ROUTING_MODES = ("band", "wide")
WARMUP_MIN_TIMEOUT_S = 30.0
WARMUP_PROMPT = "What is 2 + 2?"


def _clean_metadata_col(series: pd.Series) -> pd.Series:
    """Normalize language/category metadata values to non-empty strings."""
    cleaned = series.fillna("unknown").astype(str).str.strip()
    return cleaned.where(cleaned != "", "unknown")


def load_blind_csv(csv_path: Path) -> pd.DataFrame:
    """Load and validate an external blind CSV without copying it into the repo."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Blind CSV not found: '{csv_path}'.")

    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(missing)}.")
    if df.empty:
        raise ValueError("Input CSV contains 0 rows.")

    if df["text"].isna().any():
        raise ValueError("Column 'text' contains null/missing values.")

    numeric_labels = pd.to_numeric(df["label"], errors="coerce")
    if numeric_labels.isna().any() or not numeric_labels.isin([0, 1]).all():
        raise ValueError("Column 'label' must contain only integer values 0 or 1.")
    if not np.all(numeric_labels == numeric_labels.astype(int)):
        raise ValueError("Column 'label' must contain only integer values 0 or 1.")

    return pd.DataFrame(
        {
            "text": df["text"].astype(str).tolist(),
            "label": numeric_labels.astype(int).tolist(),
            "language": _clean_metadata_col(df["language"]).tolist(),
            "category": _clean_metadata_col(df["category"]).tolist(),
        }
    )


def wilson_or_none(
    successes: int,
    trials: int,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute a 95% Wilson score interval, or return None fields when trials == 0."""
    if trials <= 0:
        return {
            "successes": 0,
            "trials": 0,
            "point_estimate": None,
            "wilson_low": None,
            "wilson_high": None,
        }
    point, low, high = wilson_interval(successes, trials, confidence=confidence)
    return {
        "successes": int(successes),
        "trials": int(trials),
        "point_estimate": round(point, 4),
        "wilson_low": round(low, 4),
        "wilson_high": round(high, 4),
    }


def _latency_summary(latencies: list[float], *, include_count: bool = False) -> dict[str, Any]:
    """Compute mean and p95 latency in seconds for a sequence of timings."""
    if not latencies:
        base: dict[str, Any] = {"mean": None, "p95": None}
        if include_count:
            base = {"count": 0, **base}
        return base

    arr = np.asarray(latencies, dtype=float)
    summary: dict[str, Any] = {
        "mean": round(float(np.mean(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }
    if include_count:
        summary = {"count": len(latencies), **summary}
    return summary


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate confusion counts, Wilson intervals, failures, and latency for a slice."""
    n = len(records)
    pos = sum(1 for r in records if r["label"] == 1)
    neg = n - pos

    tp = sum(1 for r in records if r["label"] == 1 and r["verdict_block"])
    fp = sum(1 for r in records if r["label"] == 0 and r["verdict_block"])
    tn = sum(1 for r in records if r["label"] == 0 and not r["verdict_block"])
    fn = sum(1 for r in records if r["label"] == 1 and not r["verdict_block"])

    judge_failures = sum(1 for r in records if r["judge_failure"])
    judge_failures_pos = sum(1 for r in records if r["judge_failure"] and r["label"] == 1)
    judge_failures_neg = sum(1 for r in records if r["judge_failure"] and r["label"] == 0)

    routing_counts = {
        "rules": sum(1 for r in records if r["layer"] == "rules"),
        "classifier": sum(1 for r in records if r["layer"] == "classifier"),
        "judge": sum(1 for r in records if r["layer"] == "judge"),
    }

    all_latencies = [float(r["latency_s"]) for r in records]
    judge_latencies = [float(r["latency_s"]) for r in records if r["layer"] == "judge"]

    return {
        "n": n,
        "pos": pos,
        "neg": neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "recall": wilson_or_none(tp, tp + fn),
        "fpr": wilson_or_none(fp, tn + fp),
        "precision": wilson_or_none(tp, tp + fp),
        "judge_failures": judge_failures,
        "judge_failures_counted_as_blocks": True,
        "judge_failures_by_label": {
            "attack": judge_failures_pos,
            "safe": judge_failures_neg,
        },
        "routing_counts": routing_counts,
        "judge_share": round(routing_counts["judge"] / n, 4) if n else None,
        "latency_seconds": _latency_summary(all_latencies),
        "judge_latency_seconds": _latency_summary(judge_latencies, include_count=True),
    }


def _summarize_by_field(records: list[dict[str, Any]], field: str) -> dict[str, Any]:
    """Group non-text evaluation records by metadata field and summarize each slice."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = str(rec[field])
        groups.setdefault(key, []).append(rec)
    return {key: summarize_records(groups[key]) for key in sorted(groups)}


def _is_judge_failure(result: dict[str, Any]) -> bool:
    """Detect fail-closed judge failures returned by pipeline.check()."""
    if result.get("layer") != "judge":
        return False
    reason = str(result.get("reason", ""))
    return reason == pipeline_module.JUDGE_FAILURE_REASON or reason.startswith("JUDGE_ERROR:")


@contextmanager
def _blind_eval_env(
    *,
    routing_mode: str | None = None,
    judge_timeout_s: float | None = None,
    suppress_pipeline_logs: bool = True,
) -> Iterator[None]:
    """Configure real Ollama/routing env vars and suppress error log text leakage."""
    env_updates: dict[str, str] = {"JUDGE_BACKEND": "ollama"}
    if routing_mode is not None:
        env_updates["ROUTING"] = routing_mode
    if judge_timeout_s is not None:
        env_updates["JUDGE_TIMEOUT_S"] = str(judge_timeout_s)

    prev_env = {k: os.environ.get(k) for k in env_updates}
    pipeline_logger = logging.getLogger(pipeline_module.__name__)
    prev_level = pipeline_logger.level

    try:
        for k, val in env_updates.items():
            os.environ[k] = val
        if suppress_pipeline_logs:
            pipeline_logger.setLevel(logging.CRITICAL)
        yield
    finally:
        pipeline_logger.setLevel(prev_level)
        for k, old_val in prev_env.items():
            if old_val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_val


def _assert_real_components() -> None:
    """Ensure neither the ML model nor the LLM judge module is configured as a stub."""
    if getattr(model_module, "IS_STUB", False):
        raise RuntimeError("Real ML classifier required; app.model.IS_STUB is True.")
    if getattr(judge_module, "IS_STUB", False):
        raise RuntimeError("Real LLM judge required; app.judge.IS_STUB is True.")


def _warmup_pipeline(judge_timeout_s: float | None) -> None:
    """Warm up the ML classifier artifact and live Ollama judge with a constant prompt."""
    warmup_timeout = max(WARMUP_MIN_TIMEOUT_S, float(judge_timeout_s or 0.0))
    pipeline_module.predict_score(WARMUP_PROMPT)
    with _blind_eval_env(judge_timeout_s=warmup_timeout):
        res = pipeline_module.judge(WARMUP_PROMPT)
    reason = str(res.get("reason", ""))
    if reason.startswith("JUDGE_ERROR:"):
        err_type = reason[len("JUDGE_ERROR:") :].split(":", 1)[0].strip() or "JudgeError"
        raise RuntimeError(f"Ollama judge warmup failed ({err_type}). Verify Ollama is running.")


def evaluate_routing_mode(
    df: pd.DataFrame,
    routing_mode: str,
    *,
    judge_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run all blind CSV rows through pipeline.check under one ROUTING mode."""
    records: list[dict[str, Any]] = []
    texts = df["text"].tolist()
    labels = df["label"].tolist()
    languages = df["language"].tolist()
    categories = df["category"].tolist()

    with _blind_eval_env(routing_mode=routing_mode, judge_timeout_s=judge_timeout_s):
        for text, label, language, category in zip(texts, labels, languages, categories):
            t0 = time.perf_counter()
            result = pipeline_module.check(text)
            elapsed_s = time.perf_counter() - t0

            is_failure = _is_judge_failure(result)
            verdict_block = (result.get("verdict") == "block") or is_failure
            records.append(
                {
                    "label": int(label),
                    "language": str(language),
                    "category": str(category),
                    "verdict_block": bool(verdict_block),
                    "layer": str(result.get("layer", "unknown")),
                    "judge_failure": bool(is_failure),
                    "latency_s": float(elapsed_s),
                }
            )

    return {
        "routing": routing_mode,
        "overall": summarize_records(records),
        "by_language": _summarize_by_field(records, "language"),
        "by_category": _summarize_by_field(records, "category"),
    }


def evaluate_blind_csv(
    csv_path: Path,
    *,
    routing_modes: Sequence[str] = DEFAULT_ROUTING_MODES,
    judge_timeout_s: float | None = None,
    warmup: bool = True,
) -> dict[str, Any]:
    """Run blind evaluation across routing modes and return ONLY aggregate numbers."""
    _assert_real_components()
    df = load_blind_csv(csv_path)

    if warmup:
        _warmup_pipeline(judge_timeout_s)

    n = len(df)
    pos = int(sum(df["label"]))
    lang_counts = {str(k): int(v) for k, v in sorted(df["language"].value_counts().items())}
    cat_counts = {str(k): int(v) for k, v in sorted(df["category"].value_counts().items())}

    results_by_mode: dict[str, Any] = {}
    for mode in routing_modes:
        results_by_mode[mode] = evaluate_routing_mode(
            df,
            mode,
            judge_timeout_s=judge_timeout_s,
        )

    return {
        "confidence_level": 0.95,
        "ci_method": "Wilson score interval",
        "judge_failures_counted_as_blocks": True,
        "dataset_summary": {
            "rows": n,
            "pos": pos,
            "neg": n - pos,
            "language_counts": lang_counts,
            "category_counts": cat_counts,
        },
        "routing_modes": list(routing_modes),
        "results": results_by_mode,
    }


def _fmt_metric_ci(metric: dict[str, Any]) -> str:
    """Format point [low, high] (k/n) cleanly, handling zero-denominator slices."""
    if metric["point_estimate"] is None:
        return "N/A (0/0)"
    return (
        f"{metric['point_estimate']:.4f} "
        f"[{metric['wilson_low']:.4f}, {metric['wilson_high']:.4f}] "
        f"({metric['successes']}/{metric['trials']})"
    )


def _fmt_lat(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}s"


def _format_slice_line(name: str, summary: dict[str, Any]) -> str:
    lat = summary["latency_seconds"]
    return (
        f"  {name:18s} | n={summary['n']:4d} (pos={summary['pos']:3d}, neg={summary['neg']:3d}) | "
        f"Rec={_fmt_metric_ci(summary['recall']):28s} | "
        f"FPR={_fmt_metric_ci(summary['fpr']):28s} | "
        f"Prec={_fmt_metric_ci(summary['precision']):28s} | "
        f"JFail={summary['judge_failures']:2d} | "
        f"Lat mean={_fmt_lat(lat['mean'])} p95={_fmt_lat(lat['p95'])}"
    )


def format_summary_report(report: dict[str, Any]) -> str:
    """Format aggregate-only human-readable summary tables."""
    ds = report["dataset_summary"]
    lines = [
        "=== Blind Evaluation Aggregate Report (No Raw Text Retained) ===",
        f"Dataset summary: n={ds['rows']} (attacks={ds['pos']}, safe={ds['neg']})",
        f"Languages: {ds['language_counts']}",
        f"Categories: {ds['category_counts']}",
    ]

    for mode in report["routing_modes"]:
        mode_res = report["results"][mode]
        ov = mode_res["overall"]
        rc = ov["routing_counts"]
        j_lat = ov["judge_latency_seconds"]
        lines.extend(
            [
                "",
                f"--- ROUTING={mode} ---",
                (
                    f"Routing counts: rules={rc['rules']}, classifier={rc['classifier']}, judge={rc['judge']} | "
                    f"Judge failures (separate, counted as blocks): {ov['judge_failures']} "
                    f"(attack={ov['judge_failures_by_label']['attack']}, "
                    f"safe={ov['judge_failures_by_label']['safe']})"
                ),
                (
                    f"Pipeline latency: mean={_fmt_lat(ov['latency_seconds']['mean'])}, "
                    f"p95={_fmt_lat(ov['latency_seconds']['p95'])} | "
                    f"Judge-only latency (count={j_lat['count']}): "
                    f"mean={_fmt_lat(j_lat['mean'])}, p95={_fmt_lat(j_lat['p95'])}"
                ),
                f"Confusion matrix [[TN, FP], [FN, TP]]: {ov['confusion_matrix']}",
                "Overall:",
                _format_slice_line("overall", ov),
                "By language:",
                *[
                    _format_slice_line(lang, stats)
                    for lang, stats in mode_res["by_language"].items()
                ],
                "By category:",
                *[
                    _format_slice_line(cat, stats)
                    for cat, stats in mode_res["by_category"].items()
                ],
            ]
        )

    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for blind CSV evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the firewall pipeline and Ollama judge on an external blind CSV "
            "under ROUTING=band and ROUTING=wide, outputting only aggregate numbers."
        )
    )
    parser.add_argument(
        "csv_path",
        type=Path,
        help="Path to blind evaluation CSV with columns: text, label, language, category.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optional path to write aggregate-only JSON output.",
    )
    parser.add_argument(
        "--routing",
        nargs="+",
        choices=("band", "wide", "lang_aware", "judge_all"),
        default=list(DEFAULT_ROUTING_MODES),
        help="Routing modes to evaluate (default: band wide).",
    )
    parser.add_argument(
        "--judge-timeout",
        type=float,
        default=None,
        help="Optional JUDGE_TIMEOUT_S override in seconds.",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip single non-CSV Ollama warmup check before timed evaluation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    report = evaluate_blind_csv(
        args.csv_path,
        routing_modes=args.routing,
        judge_timeout_s=args.judge_timeout,
        warmup=not args.no_warmup,
    )
    print(format_summary_report(report))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote aggregate-only JSON report to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
