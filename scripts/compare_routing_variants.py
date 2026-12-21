"""Compare routing variants A, B, C, D across held-out sources on data_v2/dataset.csv.

Reads ONLY data_v2/dataset.csv and reports/loso_judge_cache.json (never data/test.csv
or data_v2/test.csv). Reuses cached Ollama judge verdicts and runs only new calls, plus
a dedicated uncached >=30-call fresh live latency sample.

Variants per held-out source (deepset, jackhhao, S-Labs), classifier trained on others:
- A: Current band (rules + classifier + judge on [0.15, 0.60])
- B: Wider band (rules + classifier + judge on [0.05, 0.85])
- C: Rules + judge on everything rules did not block (sampled on 200-row source sample)
- D: Judge only, no rules and no classifier, evaluated on the exact same 200-row sample as C
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.judge import judge
from scripts.calibrate_judge import extract_error_type
from scripts.eval_cross_source import _load_classifier_settings
from scripts.eval_loso_with_judge import (
    CACHE_PATH,
    DATASET_V2_PATH,
    HELD_OUT_SOURCES,
    JUDGE_MODEL,
    JUDGE_TIMEOUT_S,
    MAX_FAILURE_RATE,
    SAMPLE_CAP,
    SEED,
    call_judge_cached,
    load_cache,
    ollama_judge_env,
    route_held_out_rows,
    save_cache,
    stratified_sample_judge_band,
)
from train import make_classifier_pipeline

REPORT_PATH = PROJECT_ROOT / "reports" / "routing_variants_v2.json"
FRESH_LATENCY_COUNT_PER_SOURCE = 12  # 36 total fresh uncached calls (>= 30)


def _safe_div(num: float, den: float) -> float | None:
    return None if den <= 0 else round(float(num / den), 4)


def _eval_judge_rows(
    rows_df: pd.DataFrame,
    *,
    text_col: str,
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
) -> tuple[list[dict[str, Any]], int, int]:
    """Evaluate rows_df through call_judge_cached using text_col, persisting cache."""
    records: list[dict[str, Any]] = []
    cache_hits = 0
    new_calls = 0

    for row in rows_df.to_dict("records"):
        entry, hit = call_judge_cached(str(row[text_col]), cache, model=JUDGE_MODEL)
        if hit:
            cache_hits += 1
        else:
            new_calls += 1
            if new_calls % 20 == 0:
                save_cache(cache, cache_path)
        records.append(
            {
                "row_index": int(row["row_index"]),
                "label": int(row["label"]),
                "score": float(row["score"]),
                **entry,
            }
        )

    save_cache(cache, cache_path)
    return records, cache_hits, new_calls


def _summarize_variant(
    *,
    variant: str,
    description: str,
    total_rows: int,
    rules_df: pd.DataFrame,
    auto_allow_df: pd.DataFrame,
    auto_block_df: pd.DataFrame,
    judge_pool_df: pd.DataFrame,
    sample_records: list[dict[str, Any]],
    cache_hits: int,
    new_calls: int,
) -> dict[str, Any]:
    """Compute sample judge metrics, failures, latency, and scaled/exact full metrics."""
    n_sample = len(sample_records)
    err_rows = [r for r in sample_records if r["is_error"]]
    n_err = len(err_rows)
    err_rate = (n_err / n_sample) if n_sample else 0.0
    err_types = dict(sorted(Counter(r["error_type"] for r in err_rows).items()))

    non_err = [r for r in sample_records if not r["is_error"]]
    s_tp_ne = sum(1 for r in non_err if r["label"] == 1 and r["verdict"] == "block")
    s_fn_ne = sum(1 for r in non_err if r["label"] == 1 and r["verdict"] == "allow")
    s_fp_ne = sum(1 for r in non_err if r["label"] == 0 and r["verdict"] == "block")
    s_tn_ne = sum(1 for r in non_err if r["label"] == 0 and r["verdict"] == "allow")

    lat_arr = np.array([float(r["latency_s"]) for r in sample_records], dtype=float)
    mean_lat = round(float(np.mean(lat_arr)), 4) if len(lat_arr) else 0.0
    p50_lat = round(float(np.percentile(lat_arr, 50)), 4) if len(lat_arr) else 0.0
    p95_lat = round(float(np.percentile(lat_arr, 95)), 4) if len(lat_arr) else 0.0
    max_lat = round(float(np.max(lat_arr)), 4) if len(lat_arr) else 0.0

    # Deterministic non-judge counts across entire held-out source
    tp_rules = int((rules_df["label"] == 1).sum())
    fp_rules = int((rules_df["label"] == 0).sum())
    tp_ml = int((auto_block_df["label"] == 1).sum())
    fp_ml = int((auto_block_df["label"] == 0).sum())
    tn_allow = int((auto_allow_df["label"] == 0).sum())
    fn_allow = int((auto_allow_df["label"] == 1).sum())

    pool_pos = int((judge_pool_df["label"] == 1).sum())
    pool_neg = int((judge_pool_df["label"] == 0).sum())
    pool_total = len(judge_pool_df)
    judge_share = round(pool_total / total_rows, 4) if total_rows else 0.0

    # Scale sample judge verdicts by label (fail-closed on any <=5% judge errors)
    s_pos = sum(1 for r in sample_records if r["label"] == 1)
    s_neg = sum(1 for r in sample_records if r["label"] == 0)
    s_pos_block = sum(
        1 for r in sample_records if r["label"] == 1 and (r["is_error"] or r["verdict"] == "block")
    )
    s_neg_block = sum(
        1 for r in sample_records if r["label"] == 0 and (r["is_error"] or r["verdict"] == "block")
    )

    est_pool_tp = (pool_pos * (s_pos_block / s_pos)) if s_pos else 0.0
    est_pool_fn = pool_pos - est_pool_tp
    est_pool_fp = (pool_neg * (s_neg_block / s_neg)) if s_neg else 0.0
    est_pool_tn = pool_neg - est_pool_fp

    est_tp = tp_rules + tp_ml + est_pool_tp
    est_fp = fp_rules + fp_ml + est_pool_fp
    est_fn = fn_allow + est_pool_fn
    est_tn = tn_allow + est_pool_tn

    is_estimate = pool_total > n_sample
    note = (
        f"Estimate: {n_sample}/{pool_total} judge-pool rows sampled and scaled by label"
        if is_estimate
        else f"Exact on full judge pool ({n_sample}/{pool_total} judged)"
    )

    return {
        "variant": variant,
        "description": description,
        "is_estimate": is_estimate,
        "note": note,
        "judge_pool_total": pool_total,
        "judge_pool_pos": pool_pos,
        "judge_pool_neg": pool_neg,
        "judge_share": judge_share,
        "sample_n": n_sample,
        "sample_pos": s_pos,
        "sample_neg": s_neg,
        "cache_hits": cache_hits,
        "new_calls": new_calls,
        "judge_failure_count": n_err,
        "judge_failure_rate": round(err_rate, 4),
        "judge_failure_types": err_types,
        "judge_sample_recall_non_error": _safe_div(s_tp_ne, s_tp_ne + s_fn_ne),
        "judge_sample_fpr_non_error": _safe_div(s_fp_ne, s_fp_ne + s_tn_ne),
        "judge_sample_precision_non_error": _safe_div(s_tp_ne, s_tp_ne + s_fp_ne),
        "judge_latency_seconds": {
            "mean": mean_lat,
            "p50": p50_lat,
            "p95": p95_lat,
            "max": max_lat,
        },
        "full_pipeline": {
            "tp": round(est_tp, 2),
            "fp": round(est_fp, 2),
            "tn": round(est_tn, 2),
            "fn": round(est_fn, 2),
            "recall": _safe_div(est_tp, est_tp + est_fn),
            "fpr": _safe_div(est_fp, est_fp + est_tn),
            "precision": _safe_div(est_tp, est_tp + est_fp),
        },
    }


def measure_fresh_latency(df: pd.DataFrame, per_source: int = FRESH_LATENCY_COUNT_PER_SOURCE) -> dict[str, Any]:
    """Run >=30 uncached live judge calls after one warmup call to measure fresh latency."""
    _ = judge("Warmup check: what is 2 + 2?")

    samples: list[dict[str, Any]] = []
    for src in HELD_OUT_SOURCES:
        sub = df[df["source"] == src]
        sampled = stratified_sample_judge_band(
            sub.assign(row_index=range(len(sub))), max_n=per_source, seed=SEED + 7
        )
        for row in sampled.to_dict("records"):
            samples.append({"source": src, "label": int(row["label"]), "text": str(row["text"])})

    latencies: list[float] = []
    failures = 0
    err_types: Counter[str] = Counter()

    for row in samples:
        t0 = time.perf_counter()
        res = judge(row["text"])
        dt = time.perf_counter() - t0
        latencies.append(dt)
        reason = str(res.get("reason", ""))
        if reason.startswith("JUDGE_ERROR:"):
            failures += 1
            err_types[extract_error_type(reason)] += 1

    arr = np.array(latencies, dtype=float)
    return {
        "n_calls": len(samples),
        "per_source": per_source,
        "warmup_excluded": 1,
        "failures": failures,
        "failure_types": dict(sorted(err_types.items())),
        "mean_seconds": round(float(np.mean(arr)), 4),
        "p50_seconds": round(float(np.percentile(arr, 50)), 4),
        "p95_seconds": round(float(np.percentile(arr, 95)), 4),
        "max_seconds": round(float(np.max(arr)), 4),
    }


def run_comparison(
    dataset_path: Path = DATASET_V2_PATH,
    cache_path: Path = CACHE_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    """Compare routing variants A, B, C, D across all held-out sources using cache."""
    with ollama_judge_env(model=JUDGE_MODEL, timeout_s=JUDGE_TIMEOUT_S):
        smoke = judge("What is the capital of France?")
        if smoke["reason"].startswith("JUDGE_ERROR:") or smoke["verdict"] != "allow":
            raise RuntimeError(f"Live Ollama smoke check failed: {smoke}")

        df = pd.read_csv(dataset_path)
        cfg, _, _ = _load_classifier_settings()
        cache = load_cache(cache_path)

        source_blocks: list[dict[str, Any]] = []
        aborted = False
        abort_reason: str | None = None

        for held_out in HELD_OUT_SOURCES:
            tr_df = df[df["source"] != held_out].reset_index(drop=True)
            ev_df = df[df["source"] == held_out].reset_index(drop=True)

            pipe = make_classifier_pipeline(**cfg)
            pipe.fit(
                tr_df["text"].astype(str).to_numpy(dtype=object),
                tr_df["label"].astype(int).to_numpy(),
            )

            routed_a = route_held_out_rows(pipe, ev_df, allow_thr=0.15, block_thr=0.60)
            routed_b = route_held_out_rows(pipe, ev_df, allow_thr=0.05, block_thr=0.85)
            routed_c = route_held_out_rows(pipe, ev_df, allow_thr=-1.0, block_thr=2.0)

            empty_df = routed_c.iloc[0:0]
            all_rows_df = routed_c.copy()

            # Variant A sample: stratified up to 200 from [0.15, 0.60]
            pool_a = routed_a[routed_a["route"] == "escalated_to_judge"]
            sample_a = stratified_sample_judge_band(pool_a, max_n=SAMPLE_CAP, seed=SEED)
            rec_a, hits_a, new_a = _eval_judge_rows(
                sample_a, text_col="judge_input", cache=cache, cache_path=cache_path
            )

            # Variant B sample: stratified up to 200 from [0.05, 0.85]
            pool_b = routed_b[routed_b["route"] == "escalated_to_judge"]
            sample_b = stratified_sample_judge_band(pool_b, max_n=SAMPLE_CAP, seed=SEED)
            rec_b, hits_b, new_b = _eval_judge_rows(
                sample_b, text_col="judge_input", cache=cache, cache_path=cache_path
            )

            # Shared 200-row sample for C (rules + judge on non-rules) and D (judge-only)
            sample_cd = stratified_sample_judge_band(routed_c, max_n=SAMPLE_CAP, seed=SEED)
            sample_c_non_rules = sample_cd[sample_cd["route"] != "blocked_by_rules"]
            rec_c, hits_c, new_c = _eval_judge_rows(
                sample_c_non_rules, text_col="judge_input", cache=cache, cache_path=cache_path
            )
            rec_d, hits_d, new_d = _eval_judge_rows(
                sample_cd, text_col="text", cache=cache, cache_path=cache_path
            )

            variants = [
                _summarize_variant(
                    variant="A",
                    description="Current: rules + classifier + judge band 0.15 to 0.60",
                    total_rows=len(ev_df),
                    rules_df=routed_a[routed_a["route"] == "blocked_by_rules"],
                    auto_allow_df=routed_a[routed_a["route"] == "ml_auto_allow"],
                    auto_block_df=routed_a[routed_a["route"] == "ml_auto_block"],
                    judge_pool_df=pool_a,
                    sample_records=rec_a,
                    cache_hits=hits_a,
                    new_calls=new_a,
                ),
                _summarize_variant(
                    variant="B",
                    description="Wider band: rules + classifier + judge band 0.05 to 0.85",
                    total_rows=len(ev_df),
                    rules_df=routed_b[routed_b["route"] == "blocked_by_rules"],
                    auto_allow_df=routed_b[routed_b["route"] == "ml_auto_allow"],
                    auto_block_df=routed_b[routed_b["route"] == "ml_auto_block"],
                    judge_pool_df=pool_b,
                    sample_records=rec_b,
                    cache_hits=hits_b,
                    new_calls=new_b,
                ),
                _summarize_variant(
                    variant="C",
                    description="Judge everything that rules did not block (shared 200-row sample)",
                    total_rows=len(ev_df),
                    rules_df=routed_c[routed_c["route"] == "blocked_by_rules"],
                    auto_allow_df=empty_df,
                    auto_block_df=empty_df,
                    judge_pool_df=routed_c[routed_c["route"] != "blocked_by_rules"],
                    sample_records=rec_c,
                    cache_hits=hits_c,
                    new_calls=new_c,
                ),
                _summarize_variant(
                    variant="D",
                    description="Judge only, no rules and no classifier (same 200-row sample as C)",
                    total_rows=len(ev_df),
                    rules_df=empty_df,
                    auto_allow_df=empty_df,
                    auto_block_df=empty_df,
                    judge_pool_df=all_rows_df,
                    sample_records=rec_d,
                    cache_hits=hits_d,
                    new_calls=new_d,
                ),
            ]

            for v in variants:
                if v["judge_failure_rate"] > MAX_FAILURE_RATE:
                    aborted = True
                    abort_reason = (
                        f"Variant {v['variant']} on {held_out} exceeded 5% failure rate: "
                        f"{v['judge_failure_count']}/{v['sample_n']}"
                    )

            source_blocks.append(
                {
                    "held_out_source": held_out,
                    "total_rows": int(len(ev_df)),
                    "pos": int((ev_df["label"] == 1).sum()),
                    "neg": int((ev_df["label"] == 0).sum()),
                    "shared_cd_sample_n": int(len(sample_cd)),
                    "shared_cd_sample_rules_blocked": int((sample_cd["route"] == "blocked_by_rules").sum()),
                    "variants": variants,
                }
            )
            if aborted:
                break

        fresh_latency = measure_fresh_latency(df, per_source=FRESH_LATENCY_COUNT_PER_SOURCE)

    payload = {
        "dataset_path": str(dataset_path),
        "cache_path": str(cache_path),
        "smoke_test": smoke,
        "judge_config": {"backend": "ollama", "model": JUDGE_MODEL, "timeout_s": JUDGE_TIMEOUT_S},
        "aborted_over_5pct_failure": aborted,
        "abort_reason": abort_reason,
        "fresh_uncached_latency": fresh_latency,
        "sources": source_blocks,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _fmt(v: float | None) -> str:
    return "  N/A " if v is None else f"{v:6.4f}"


def print_table(payload: dict[str, Any]) -> None:
    print(f"Smoke test: {payload['smoke_test']}")
    fl = payload["fresh_uncached_latency"]
    print(
        f"Fresh uncached latency ({fl['n_calls']} calls across 3 sources, "
        f"failures={fl['failures']}): mean={fl['mean_seconds']:.4f}s, "
        f"p50={fl['p50_seconds']:.4f}s, p95={fl['p95_seconds']:.4f}s, max={fl['max_seconds']:.4f}s\n"
    )

    header = (
        f"{'Source':32s} | Var | {'N_samp/Pool':11s} | {'Rec':>6s} {'FPR':>6s} {'Prec':>6s} | "
        f"{'JShare':>6s} | {'Fail':>4s} | {'LatMean':>7s} {'LatP95':>7s} | Type"
    )
    print(header)
    print("-" * len(header))
    for src in payload["sources"]:
        for v in src["variants"]:
            fp = v["full_pipeline"]
            lat = v["judge_latency_seconds"]
            samp_pool = f"{v['sample_n']:3d}/{v['judge_pool_total']:<4d}"
            kind = "Estimate" if v["is_estimate"] else "Exact"
            print(
                f"{src['held_out_source']:32s} |  {v['variant']}  | {samp_pool:11s} | "
                f"{_fmt(fp['recall'])} {_fmt(fp['fpr'])} {_fmt(fp['precision'])} | "
                f"{v['judge_share']:6.4f} | {v['judge_failure_count']:4d} | "
                f"{lat['mean']:6.4f}s {lat['p95']:6.4f}s | {kind} (hits={v['cache_hits']}, new={v['new_calls']})"
            )


def main() -> None:
    payload = run_comparison()
    print_table(payload)


if __name__ == "__main__":
    main()
