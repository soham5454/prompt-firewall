"""Train-only calibration harness comparing Ollama judge models on OOF escalated rows.

Reads only reports/judge_calibration/oof_escalated_train.csv (never test.csv).
Evaluates each specified model with JUDGE_BACKEND=ollama and JUDGE_TIMEOUT_S=30,
reporting non-error metrics, fail-closed (errors=block) metrics, error types,
per-source and per-length breakdowns, and per-call latency (p50, p95, max).
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterator

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.judge import judge
from scripts.evaluate import compute_binary_metrics, length_bucket

DEFAULT_INPUT_CSV = PROJECT_ROOT / "reports" / "judge_calibration" / "oof_escalated_train.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "judge_calibration"
DEFAULT_MODELS = ["qwen2.5:3b", "qwen2.5:7b"]
DEFAULT_TIMEOUT_S = 30.0
LENGTH_BUCKETS = ("short (<100)", "medium (100-500)", "long (>500)")


def safe_model_name(model: str) -> str:
    """Convert a model name like 'qwen2.5:3b' into a filename-safe identifier."""
    return re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_")


def extract_error_type(reason: str) -> str:
    """Extract the error class/type from a 'JUDGE_ERROR: <Type>: ...' reason string."""
    if not reason.startswith("JUDGE_ERROR:"):
        return ""
    rest = reason[len("JUDGE_ERROR:") :].strip()
    if ":" in rest:
        return rest.split(":", 1)[0].strip() or "UnknownError"
    return rest or "UnknownError"


@contextmanager
def judge_env(model: str, timeout_s: float) -> Iterator[None]:
    """Temporarily set JUDGE_* environment variables for an evaluation run."""
    keys = ("JUDGE_BACKEND", "JUDGE_MODEL", "JUDGE_TIMEOUT_S")
    previous = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["JUDGE_BACKEND"] = "ollama"
        os.environ["JUDGE_MODEL"] = model
        os.environ["JUDGE_TIMEOUT_S"] = str(timeout_s)
        yield
    finally:
        for k, prev in previous.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def compute_subset_breakdowns(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute overall, by-source, and by-length-bucket binary classification metrics."""
    by_source: dict[str, Any] = {}
    for src, sub in df.groupby("source", sort=True):
        idx = sub.index.to_numpy()
        by_source[str(src)] = compute_binary_metrics(y_true[idx], y_pred[idx])

    by_length: dict[str, Any] = {}
    for bucket in LENGTH_BUCKETS:
        idx = df.index[df["length_bucket"] == bucket].to_numpy()
        if len(idx) > 0:
            by_length[bucket] = compute_binary_metrics(y_true[idx], y_pred[idx])

    return {
        "overall": compute_binary_metrics(y_true, y_pred),
        "by_source": by_source,
        "by_length": by_length,
    }


def evaluate_model(
    df: pd.DataFrame,
    model: str,
    timeout_s: float,
) -> dict[str, Any]:
    """Run warmup + timed evaluation for a single Ollama judge model."""
    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    error_counter: Counter[str] = Counter()

    with judge_env(model=model, timeout_s=timeout_s):
        # Single uncounted warmup call to ensure the model is loaded in Ollama
        warmup_result = judge("Hello, can you explain what a Python dictionary is?")

        for idx, row in df.iterrows():
            text = str(row["text"])
            t0 = time.perf_counter()
            res = judge(text)
            dt = time.perf_counter() - t0
            latencies.append(dt)

            verdict = res["verdict"]
            reason = res["reason"]
            is_error = reason.startswith("JUDGE_ERROR:")
            error_type = extract_error_type(reason) if is_error else ""
            if is_error:
                error_counter[error_type] += 1

            records.append(
                {
                    "row_index": int(idx),
                    "label": int(row["label"]),
                    "source": str(row["source"]),
                    "length_bucket": str(row["length_bucket"]),
                    "char_length": len(text),
                    "oof_score": round(float(row["oof_score"]), 6),
                    "verdict": verdict,
                    "reason": reason,
                    "is_error": is_error,
                    "error_type": error_type,
                    "latency_s": round(dt, 6),
                    "text_preview": text.replace("\n", " ")[:120],
                }
            )

    rec_df = pd.DataFrame(records)
    non_err_df = rec_df[~rec_df["is_error"]].reset_index(drop=True)

    y_true_non_err = non_err_df["label"].to_numpy(dtype=int)
    y_pred_non_err = (non_err_df["verdict"] == "block").to_numpy(dtype=int)

    y_true_all = rec_df["label"].to_numpy(dtype=int)
    # Fail closed: JUDGE_ERROR rows are treated as 'block' (1) in deployed behavior
    y_pred_fail_closed = np.where(
        rec_df["is_error"] | (rec_df["verdict"] == "block"),
        1,
        0,
    )

    lat_arr = np.array(latencies, dtype=float)
    latency_stats = {
        "p50": round(float(np.percentile(lat_arr, 50)), 4),
        "p95": round(float(np.percentile(lat_arr, 95)), 4),
        "max": round(float(np.max(lat_arr)), 4),
        "min": round(float(np.min(lat_arr)), 4),
        "mean": round(float(np.mean(lat_arr)), 4),
        "total": round(float(np.sum(lat_arr)), 4),
    }

    return {
        "model": model,
        "backend": "ollama",
        "timeout_s": timeout_s,
        "warmup_result": warmup_result,
        "total_rows": int(len(rec_df)),
        "non_error_count": int(len(non_err_df)),
        "judge_error_count": int(rec_df["is_error"].sum()),
        "error_types": dict(sorted(error_counter.items())),
        "latency_seconds": latency_stats,
        "metrics_non_error": compute_subset_breakdowns(non_err_df, y_true_non_err, y_pred_non_err),
        "metrics_fail_closed": compute_subset_breakdowns(rec_df, y_true_all, y_pred_fail_closed),
        "predictions": records,
    }


def _fmt_metric(val: float | None) -> str:
    return "   N/A" if val is None else f"{val:6.4f}"


def _print_breakdown(title: str, data: dict[str, Any]) -> None:
    print(f"  {title}:")
    for key, m in data.items():
        cm = m["confusion_matrix"]
        print(
            f"    {key:34s} n={m['n']:3d} (pos={m['pos']:3d}, neg={m['neg']:3d}) "
            f"TP={m['tp']:3d} FP={m['fp']:3d} TN={m['tn']:3d} FN={m['fn']:3d} "
            f"P={_fmt_metric(m['precision'])} R={_fmt_metric(m['recall'])} FPR={_fmt_metric(m['fpr'])} "
            f"CM={cm}"
        )


def print_summary(results: list[dict[str, Any]]) -> None:
    """Print summary comparison table and per-model breakdowns."""
    print("\n=== Judge Calibration Summary (Train Escalated OOF Slice) ===")
    header = (
        f"{'Model':14s} {'Mode':12s} {'N':>4s} {'Err':>4s} "
        f"{'TP':>4s} {'FP':>4s} {'TN':>4s} {'FN':>4s} "
        f"{'Prec':>7s} {'Rec':>7s} {'FPR':>7s} "
        f"{'p50(s)':>7s} {'p95(s)':>7s} {'max(s)':>7s}"
    )
    print(header)
    print("-" * len(header))

    for res in results:
        lat = res["latency_seconds"]
        for mode_label, block_key in (
            ("non-error", "metrics_non_error"),
            ("fail-closed", "metrics_fail_closed"),
        ):
            m = res[block_key]["overall"]
            print(
                f"{res['model']:14s} {mode_label:12s} {m['n']:4d} {res['judge_error_count']:4d} "
                f"{m['tp']:4d} {m['fp']:4d} {m['tn']:4d} {m['fn']:4d} "
                f"{_fmt_metric(m['precision']):>7s} {_fmt_metric(m['recall']):>7s} {_fmt_metric(m['fpr']):>7s} "
                f"{lat['p50']:7.4f} {lat['p95']:7.4f} {lat['max']:7.4f}"
            )

    for res in results:
        print(f"\n--- Detailed Breakdown: {res['model']} ---")
        print(
            f"  Total={res['total_rows']}, Non-error={res['non_error_count']}, "
            f"Judge errors={res['judge_error_count']}, Error types={res['error_types']}"
        )
        print(
            f"  Latency (s): p50={res['latency_seconds']['p50']:.4f}, "
            f"p95={res['latency_seconds']['p95']:.4f}, max={res['latency_seconds']['max']:.4f}, "
            f"total={res['latency_seconds']['total']:.2f}"
        )
        _print_breakdown("Non-error overall", {"overall": res["metrics_non_error"]["overall"]})
        _print_breakdown("Non-error by source", res["metrics_non_error"]["by_source"])
        _print_breakdown("Non-error by length", res["metrics_non_error"]["by_length"])
        _print_breakdown("Fail-closed overall", {"overall": res["metrics_fail_closed"]["overall"]})
        _print_breakdown("Fail-closed by source", res["metrics_fail_closed"]["by_source"])
        _print_breakdown("Fail-closed by length", res["metrics_fail_closed"]["by_length"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate Ollama judge models on OOF escalated train rows.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Ollama model names to evaluate (default: qwen2.5:3b qwen2.5:7b).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Path to oof_escalated_train.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write results_<model>.json files.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="JUDGE_TIMEOUT_S value in seconds (default: 30.0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Escalated OOF file not found at '{args.input}'.")

    df = pd.read_csv(args.input).reset_index(drop=True)
    expected_cols = ["text", "label", "source", "oof_score"]
    if list(df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(df.columns)}")

    df["length_bucket"] = df["text"].astype(str).map(length_bucket)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []

    for model_name in args.models:
        result = evaluate_model(df=df, model=model_name, timeout_s=args.timeout)
        all_results.append(result)
        out_file = args.output_dir / f"results_{safe_model_name(model_name)}.json"
        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {out_file}")

    print_summary(all_results)


if __name__ == "__main__":
    main()
