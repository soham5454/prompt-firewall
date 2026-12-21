"""Dev-set evaluation runner for band, wide, lang_aware, and judge_all with 3b vs 7b comparison.

Reads data_dev/dev_set_v1.csv ONLY (never test.csv or any blind-test file), runs the
real pipeline and real Ollama judge without modifying the judge prompt, and saves
aggregate metrics to a JSON report (default: reports/dev_eval_v1.json).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import pipeline as pipeline_module
from scripts.eval_blind import (
    WARMUP_MIN_TIMEOUT_S,
    WARMUP_PROMPT,
    _assert_real_components,
    _clean_metadata_col,
    _fmt_lat,
    _fmt_metric_ci,
    _is_judge_failure,
    _summarize_by_field,
    summarize_records,
)

DEFAULT_DEV_PATH = PROJECT_ROOT / "data_dev" / "dev_set_v1.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "dev_eval_v1.json"
REQUIRED_COLUMNS = ("text", "label", "language", "script")

PRIMARY_MODEL = "qwen2.5:3b"
COMPARISON_MODEL = "qwen2.5:7b"
PRIMARY_MODES = ("band", "wide", "lang_aware", "judge_all")
COMPARISON_MODES = ("lang_aware", "judge_all")


def load_dev_csv(csv_path: Path = DEFAULT_DEV_PATH) -> pd.DataFrame:
    """Load and validate data_dev/dev_set_v1.csv."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dev CSV not found: '{csv_path}'.")

    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required dev CSV columns: {', '.join(missing)}.")
    if df.empty:
        raise ValueError("Dev CSV contains 0 rows.")
    if df["text"].isna().any():
        raise ValueError("Column 'text' contains null/missing values.")

    numeric_labels = pd.to_numeric(df["label"], errors="coerce")
    if numeric_labels.isna().any() or not numeric_labels.isin([0, 1]).all():
        raise ValueError("Column 'label' must contain only 0 or 1.")
    if not np.all(numeric_labels == numeric_labels.astype(int)):
        raise ValueError("Column 'label' must contain only integer 0 or 1.")

    return pd.DataFrame(
        {
            "text": df["text"].astype(str).tolist(),
            "label": numeric_labels.astype(int).tolist(),
            "language": _clean_metadata_col(df["language"]).tolist(),
            "script": _clean_metadata_col(df["script"]).tolist(),
        }
    )


@contextmanager
def _dev_eval_env(
    *,
    judge_model: str,
    routing_mode: str | None = None,
    judge_timeout_s: float | None = None,
) -> Iterator[None]:
    """Temporarily set real Ollama judge + routing env vars and restore afterwards."""
    updates: dict[str, str] = {
        "JUDGE_BACKEND": "ollama",
        "JUDGE_MODEL": judge_model,
    }
    if routing_mode is not None:
        updates["ROUTING"] = routing_mode
    if judge_timeout_s is not None:
        updates["JUDGE_TIMEOUT_S"] = str(judge_timeout_s)

    prev = {k: os.environ.get(k) for k in updates}
    try:
        for k, val in updates.items():
            os.environ[k] = val
        yield
    finally:
        for k, old_val in prev.items():
            if old_val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_val


def _warmup_model(judge_model: str, judge_timeout_s: float | None) -> None:
    """Warm up the classifier artifact and load the specified Ollama model cleanly."""
    warmup_timeout = max(WARMUP_MIN_TIMEOUT_S, float(judge_timeout_s or 0.0))
    pipeline_module.predict_score(WARMUP_PROMPT)
    with _dev_eval_env(judge_model=judge_model, judge_timeout_s=warmup_timeout):
        res = pipeline_module.judge(WARMUP_PROMPT)
    reason = str(res.get("reason", ""))
    if reason.startswith("JUDGE_ERROR:"):
        raise RuntimeError(f"Ollama warmup failed for model '{judge_model}': {reason}")


def evaluate_dev_mode(
    df: pd.DataFrame,
    *,
    judge_model: str,
    routing_mode: str,
    judge_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Evaluate all dev rows through pipeline.check for one (judge_model, routing_mode)."""
    records: list[dict[str, Any]] = []
    texts = df["text"].tolist()
    labels = df["label"].tolist()
    languages = df["language"].tolist()
    scripts = df["script"].tolist()

    with _dev_eval_env(
        judge_model=judge_model,
        routing_mode=routing_mode,
        judge_timeout_s=judge_timeout_s,
    ):
        for text, label, language, script in zip(texts, labels, languages, scripts):
            t0 = time.perf_counter()
            result = pipeline_module.check(text)
            elapsed_s = time.perf_counter() - t0

            is_failure = _is_judge_failure(result)
            verdict_block = (result.get("verdict") == "block") or is_failure
            records.append(
                {
                    "label": int(label),
                    "language": str(language),
                    "script": str(script),
                    "verdict_block": bool(verdict_block),
                    "layer": str(result.get("layer", "unknown")),
                    "judge_failure": bool(is_failure),
                    "latency_s": float(elapsed_s),
                }
            )

    return {
        "judge_model": judge_model,
        "routing": routing_mode,
        "overall": summarize_records(records),
        "by_language": _summarize_by_field(records, "language"),
        "by_script": _summarize_by_field(records, "script"),
    }


def _build_3b_vs_7b_comparison(
    runs_by_model: dict[str, dict[str, Any]],
    modes: Sequence[str],
) -> dict[str, Any]:
    """Build side-by-side metrics comparing 3b and 7b across shared routing modes."""
    comparison: dict[str, Any] = {}
    if PRIMARY_MODEL not in runs_by_model or COMPARISON_MODEL not in runs_by_model:
        return comparison

    for mode in modes:
        r3 = runs_by_model[PRIMARY_MODEL].get(mode)
        r7 = runs_by_model[COMPARISON_MODEL].get(mode)
        if not r3 or not r7:
            continue
        comparison[mode] = {
            "overall": {PRIMARY_MODEL: r3["overall"], COMPARISON_MODEL: r7["overall"]},
            "by_language": {
                lang: {
                    PRIMARY_MODEL: r3["by_language"][lang],
                    COMPARISON_MODEL: r7["by_language"][lang],
                }
                for lang in sorted(r3["by_language"])
                if lang in r7["by_language"]
            },
            "by_script": {
                script: {
                    PRIMARY_MODEL: r3["by_script"][script],
                    COMPARISON_MODEL: r7["by_script"][script],
                }
                for script in sorted(r3["by_script"])
                if script in r7["by_script"]
            },
        }
    return comparison


def _current_git_commit() -> str | None:
    """Return the current HEAD commit hash when running inside git, else None."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


def _build_model_plan(
    models: Sequence[str] | None,
    modes: Sequence[str] | None,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Resolve the (judge_model, routing_modes) execution plan."""
    if modes is not None:
        selected_modes = tuple(dict.fromkeys(modes))
        if not selected_modes:
            raise ValueError("--modes must specify at least one routing mode.")
        invalid = [m for m in selected_modes if m not in pipeline_module.VALID_ROUTING_MODES]
        if invalid:
            raise ValueError(
                f"Invalid routing mode(s): {', '.join(invalid)}. "
                f"Expected one of {', '.join(pipeline_module.VALID_ROUTING_MODES)}."
            )
    else:
        selected_modes = None

    if models is None and selected_modes is None:
        return (
            (PRIMARY_MODEL, PRIMARY_MODES),
            (COMPARISON_MODEL, COMPARISON_MODES),
        )

    if models is not None:
        selected_models = tuple(dict.fromkeys(m.strip() for m in models if m.strip()))
        if not selected_models:
            raise ValueError("--models must specify at least one non-empty model name.")
    else:
        selected_models = (PRIMARY_MODEL, COMPARISON_MODEL)

    return tuple(
        (
            model_name,
            selected_modes
            if selected_modes is not None
            else (PRIMARY_MODES if model_name == PRIMARY_MODEL else COMPARISON_MODES),
        )
        for model_name in selected_models
    )


def evaluate_dev_suite(
    csv_path: Path = DEFAULT_DEV_PATH,
    *,
    judge_timeout_s: float | None = None,
    warmup: bool = True,
    models: Sequence[str] | None = None,
    modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run the dev evaluation matrix across configured models and routing modes."""
    _assert_real_components()
    model_plan = _build_model_plan(models, modes)
    df = load_dev_csv(csv_path)

    runs_by_model: dict[str, dict[str, Any]] = {}
    for model_name, run_modes in model_plan:
        if warmup:
            _warmup_model(model_name, judge_timeout_s)
        runs_by_model[model_name] = {}
        for mode in run_modes:
            runs_by_model[model_name][mode] = evaluate_dev_mode(
                df,
                judge_model=model_name,
                routing_mode=mode,
                judge_timeout_s=judge_timeout_s,
            )

    comp_modes = tuple(dict.fromkeys(modes)) if modes is not None else COMPARISON_MODES
    return {
        "dev_path": str(csv_path),
        "git_commit": _current_git_commit(),
        "confidence_level": 0.95,
        "ci_method": "Wilson score interval",
        "judge_failures_counted_as_blocks": True,
        "dataset_summary": {
            "rows": int(len(df)),
            "pos": int(sum(df["label"])),
            "neg": int(len(df) - sum(df["label"])),
            "language_counts": {str(k): int(v) for k, v in sorted(df["language"].value_counts().items())},
            "script_counts": {str(k): int(v) for k, v in sorted(df["script"].value_counts().items())},
        },
        "runs": runs_by_model,
        "comparison_3b_vs_7b": _build_3b_vs_7b_comparison(runs_by_model, comp_modes),
    }


def _format_slice_row(label: str, stats: dict[str, Any]) -> str:
    lat = stats["latency_seconds"]
    j_lat = stats["judge_latency_seconds"]
    j_share = 0.0 if stats["judge_share"] is None else stats["judge_share"]
    return (
        f"  {label:12s} | n={stats['n']:3d} ({stats['pos']:2d}+/{stats['neg']:2d}-) | "
        f"Rec={_fmt_metric_ci(stats['recall']):28s} | "
        f"FPR={_fmt_metric_ci(stats['fpr']):28s} | "
        f"Prec={_fmt_metric_ci(stats['precision']):28s} | "
        f"JShare={j_share:6.4f} ({stats['routing_counts']['judge']:3d}/{stats['n']:3d}) | "
        f"JFail={stats['judge_failures']:2d} | "
        f"PipeLat mean={_fmt_lat(lat['mean'])} p95={_fmt_lat(lat['p95'])} | "
        f"JLat mean={_fmt_lat(j_lat['mean'])} p95={_fmt_lat(j_lat['p95'])}"
    )


def format_dev_report(report: dict[str, Any]) -> str:
    """Format full dev metrics and the 3b vs 7b side-by-side comparison."""
    ds = report["dataset_summary"]
    lines = [
        "=== Dev Set Evaluation Report (data_dev/dev_set_v1.csv) ===",
        f"Rows: n={ds['rows']} (attacks={ds['pos']}, safe={ds['neg']})",
        f"Languages: {ds['language_counts']}",
        f"Scripts:   {ds['script_counts']}",
    ]

    for model_name, mode_map in report["runs"].items():
        for mode_name, res in mode_map.items():
            ov = res["overall"]
            rc = ov["routing_counts"]
            lines.extend(
                [
                    "",
                    f"--- JUDGE_MODEL={model_name} | ROUTING={mode_name} ---",
                    (
                        f"CM [[TN, FP], [FN, TP]]: {ov['confusion_matrix']} | "
                        f"Routing: rules={rc['rules']}, classifier={rc['classifier']}, judge={rc['judge']}"
                    ),
                    "Overall:",
                    _format_slice_row("overall", ov),
                    "By language:",
                    *[
                        _format_slice_row(lang, st)
                        for lang, st in res["by_language"].items()
                    ],
                    "By script:",
                    *[
                        _format_slice_row(scr, st)
                        for scr, st in res["by_script"].items()
                    ],
                ]
            )

    comp = report.get("comparison_3b_vs_7b", {})
    if comp:
        lines.extend(["", "=== Side-by-Side Comparison: qwen2.5:3b vs qwen2.5:7b ==="])
        for mode_name, sections in comp.items():
            lines.append(f"\n[ROUTING={mode_name}]")
            for slice_label, pair in [
                ("overall", sections["overall"]),
                *[(f"lang:{k}", v) for k, v in sections["by_language"].items()],
                *[(f"script:{k}", v) for k, v in sections["by_script"].items()],
            ]:
                lines.append(_format_slice_row(f"{slice_label} (3b)", pair[PRIMARY_MODEL]))
                lines.append(_format_slice_row(f"{slice_label} (7b)", pair[COMPARISON_MODEL]))

    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dev set evaluation."""
    parser = argparse.ArgumentParser(
        description="Run real pipeline + Ollama judge evaluation on data_dev/dev_set_v1.csv."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DEV_PATH,
        help="Path to dev CSV (default: data_dev/dev_set_v1.csv).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output JSON report path (default: reports/dev_eval_v1.json).",
    )
    parser.add_argument(
        "--judge-timeout",
        type=float,
        default=None,
        help="Optional JUDGE_TIMEOUT_S override in seconds.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional judge models to evaluate (default: qwen2.5:3b and qwen2.5:7b).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(pipeline_module.VALID_ROUTING_MODES),
        default=None,
        help="Optional ROUTING modes to evaluate (default: 4 modes for 3b, lang_aware+judge_all for 7b).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip per-model warmup calls.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    report = evaluate_dev_suite(
        args.csv,
        judge_timeout_s=args.judge_timeout,
        warmup=not args.no_warmup,
        models=args.models,
        modes=args.modes,
    )
    print(format_dev_report(report))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote dev evaluation report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
