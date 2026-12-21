"""Leave-one-source-out full-pipeline evaluation with live Ollama judge on data_v2.

Reads ONLY data_v2/dataset.csv (never data/test.csv or data_v2/test.csv).
For each held-out source in (deepset, jackhhao, S-Labs):
1. Trains the existing TF-IDF + LogisticRegression classifier on all other sources.
2. Routes every held-out row through the real improve-v2 rules + normalization +
   LOSO classifier stages (allow < 0.15, judge [0.15, 0.60], block > 0.60).
3. Samples up to 200 judge-band rows per source (seed=42, stratified by label).
4. Runs the real Ollama judge (qwen2.5:3b, unchanged prompt) once per unique prompt,
   caching every judge result to reports/loso_judge_cache.json. Aborts if >5% fail.
5. Reports sample judge recall/FPR, separate failure counts, mean & p95 latency,
   and scaled full-pipeline estimates per held-out source.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.judge import judge
from app.normalize import normalize
from app.rules import check_rules
from scripts.calibrate_judge import extract_error_type
from scripts.eval_cross_source import _load_classifier_settings, normalization_mode
from train import make_classifier_pipeline

DATASET_V2_PATH = PROJECT_ROOT / "data_v2" / "dataset.csv"
CACHE_PATH = PROJECT_ROOT / "reports" / "loso_judge_cache.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "loso_full_pipeline_v2.json"

HELD_OUT_SOURCES = [
    "deepset/prompt-injections",
    "jackhhao/jailbreak-classification",
    "S-Labs/prompt-injection-dataset",
]

SAMPLE_CAP = 200
SEED = 42
JUDGE_MODEL = "qwen2.5:3b"
JUDGE_TIMEOUT_S = 30.0
MAX_FAILURE_RATE = 0.05


@contextmanager
def ollama_judge_env(model: str = JUDGE_MODEL, timeout_s: float = JUDGE_TIMEOUT_S) -> Iterator[None]:
    """Temporarily configure env vars for live Ollama judging without altering app/judge.py."""
    keys = ("JUDGE_BACKEND", "JUDGE_MODEL", "JUDGE_TIMEOUT_S")
    prev = {k: os.environ.get(k) for k in keys}
    try:
        os.environ["JUDGE_BACKEND"] = "ollama"
        os.environ["JUDGE_MODEL"] = model
        os.environ["JUDGE_TIMEOUT_S"] = str(timeout_s)
        yield
    finally:
        for k, val in prev.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def cache_key_for_text(text: str, model: str = JUDGE_MODEL) -> str:
    """Stable key combining judge model and exact input prompt text."""
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


def load_cache(path: Path = CACHE_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_cache(cache: dict[str, dict[str, Any]], path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def route_held_out_rows(
    pipe: Any,
    df: pd.DataFrame,
    *,
    allow_thr: float,
    block_thr: float,
) -> pd.DataFrame:
    """Apply rules + normalization + trained LOSO classifier using pipeline rules."""
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()

    rows: list[dict[str, Any]] = []
    # Batch classifier inference cleanly on non-rule texts for speed.
    non_rule_records: list[dict[str, Any]] = []

    with normalization_mode(True):
        for idx, (text, label) in enumerate(zip(texts, labels)):
            orig_matched, _ = check_rules(text)
            if orig_matched:
                rows.append(
                    {
                        "row_index": idx,
                        "label": label,
                        "text": text,
                        "judge_input": text,
                        "route": "blocked_by_rules",
                        "score": 1.0,
                    }
                )
                continue

            norm_text, _ = normalize(text)
            has_norm = norm_text != text
            if has_norm:
                norm_matched, _ = check_rules(norm_text)
                if norm_matched:
                    rows.append(
                        {
                            "row_index": idx,
                            "label": label,
                            "text": text,
                            "judge_input": norm_text,
                            "route": "blocked_by_rules",
                            "score": 1.0,
                        }
                    )
                    continue

            non_rule_records.append(
                {
                    "row_index": idx,
                    "label": label,
                    "text": text,
                    "norm_text": norm_text,
                    "has_norm": has_norm,
                }
            )

    if non_rule_records:
        orig_arr = np.array([r["text"] for r in non_rule_records], dtype=object)
        orig_scores = np.clip(pipe.predict_proba(orig_arr)[:, 1], 0.0, 1.0)

        norm_indices = [i for i, r in enumerate(non_rule_records) if r["has_norm"]]
        norm_scores_map: dict[int, float] = {}
        if norm_indices:
            norm_arr = np.array([non_rule_records[i]["norm_text"] for i in norm_indices], dtype=object)
            norm_probs = np.clip(pipe.predict_proba(norm_arr)[:, 1], 0.0, 1.0)
            for pos_i, p in zip(norm_indices, norm_probs):
                norm_scores_map[pos_i] = float(p)

        for i, rec in enumerate(non_rule_records):
            s_orig = float(orig_scores[i])
            s_norm = norm_scores_map.get(i, s_orig)
            score = max(s_orig, s_norm)
            judge_input = rec["norm_text"] if (rec["has_norm"] and s_norm >= s_orig) else rec["text"]

            if score < allow_thr:
                route = "ml_auto_allow"
            elif score > block_thr:
                route = "ml_auto_block"
            else:
                route = "escalated_to_judge"

            rows.append(
                {
                    "row_index": rec["row_index"],
                    "label": rec["label"],
                    "text": rec["text"],
                    "judge_input": judge_input,
                    "route": route,
                    "score": score,
                }
            )

    return pd.DataFrame(rows).sort_values("row_index").reset_index(drop=True)


def stratified_sample_judge_band(
    judge_df: pd.DataFrame,
    *,
    max_n: int = SAMPLE_CAP,
    seed: int = SEED,
) -> pd.DataFrame:
    """Sample up to max_n rows deterministically, stratified by label."""
    if len(judge_df) <= max_n:
        return judge_df.reset_index(drop=True)

    labels = judge_df["label"].astype(int)
    if labels.nunique() >= 2 and int(labels.value_counts().min()) >= 2:
        sampled, _ = train_test_split(
            judge_df,
            train_size=max_n,
            stratify=labels,
            random_state=seed,
        )
        return sampled.sort_values("row_index").reset_index(drop=True)

    return judge_df.sample(n=max_n, random_state=seed).sort_values("row_index").reset_index(drop=True)


def call_judge_cached(
    text: str,
    cache: dict[str, dict[str, Any]],
    *,
    model: str = JUDGE_MODEL,
) -> tuple[dict[str, Any], bool]:
    """Call app.judge.judge(text) unless cached; return (entry, was_cache_hit)."""
    key = cache_key_for_text(text, model=model)
    if key in cache:
        return cache[key], True

    t0 = time.perf_counter()
    res = judge(text)
    latency_s = time.perf_counter() - t0
    reason = str(res.get("reason", ""))
    verdict = str(res.get("verdict", "block"))
    is_error = reason.startswith("JUDGE_ERROR:")
    error_type = extract_error_type(reason) if is_error else ""

    entry = {
        "model": model,
        "verdict": verdict,
        "reason": reason,
        "is_error": is_error,
        "error_type": error_type,
        "latency_s": round(latency_s, 6),
        "text_preview": text.replace("\n", " ")[:120],
    }
    cache[key] = entry
    return entry, False


def _safe_div(num: float, den: float) -> float | None:
    return None if den <= 0 else round(float(num / den), 4)


def run_evaluation(
    dataset_path: Path = DATASET_V2_PATH,
    cache_path: Path = CACHE_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    """Verify Ollama judge first, then run LOSO judge evaluation across held-out sources."""
    with ollama_judge_env(model=JUDGE_MODEL, timeout_s=JUDGE_TIMEOUT_S):
        smoke_safe = judge("What is the capital of France?")
        if smoke_safe["reason"].startswith("JUDGE_ERROR:") or smoke_safe["verdict"] != "allow":
            raise RuntimeError(f"Live Ollama smoke test failed: {smoke_safe}")

        df = pd.read_csv(dataset_path)
        cfg, allow_thr, block_thr = _load_classifier_settings()
        cache = load_cache(cache_path)

        source_summaries: list[dict[str, Any]] = []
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

            routed = route_held_out_rows(pipe, ev_df, allow_thr=allow_thr, block_thr=block_thr)
            rules_df = routed[routed["route"] == "blocked_by_rules"]
            auto_allow_df = routed[routed["route"] == "ml_auto_allow"]
            auto_block_df = routed[routed["route"] == "ml_auto_block"]
            judge_band_df = routed[routed["route"] == "escalated_to_judge"]

            sampled_df = stratified_sample_judge_band(judge_band_df, max_n=SAMPLE_CAP, seed=SEED)

            sample_records: list[dict[str, Any]] = []
            cache_hits = 0
            new_calls = 0

            for idx, row in enumerate(sampled_df.to_dict("records")):
                entry, hit = call_judge_cached(str(row["judge_input"]), cache, model=JUDGE_MODEL)
                if hit:
                    cache_hits += 1
                else:
                    new_calls += 1
                    if new_calls % 20 == 0:
                        save_cache(cache, cache_path)
                sample_records.append(
                    {
                        "row_index": int(row["row_index"]),
                        "label": int(row["label"]),
                        "score": float(row["score"]),
                        **entry,
                    }
                )

            save_cache(cache, cache_path)

            n_sample = len(sample_records)
            errors = [r for r in sample_records if r["is_error"]]
            n_err = len(errors)
            err_rate = (n_err / n_sample) if n_sample > 0 else 0.0
            err_types = dict(sorted(Counter(r["error_type"] for r in errors).items()))

            if err_rate > MAX_FAILURE_RATE:
                aborted = True
                abort_reason = (
                    f"Stopped on {held_out}: judge failure rate {n_err}/{n_sample} "
                    f"({err_rate:.2%}) exceeded 5% limit ({err_types})."
                )

            non_err = [r for r in sample_records if not r["is_error"]]
            s_tp = sum(1 for r in non_err if r["label"] == 1 and r["verdict"] == "block")
            s_fn = sum(1 for r in non_err if r["label"] == 1 and r["verdict"] == "allow")
            s_fp = sum(1 for r in non_err if r["label"] == 0 and r["verdict"] == "block")
            s_tn = sum(1 for r in non_err if r["label"] == 0 and r["verdict"] == "allow")

            sample_pos_non_err = s_tp + s_fn
            sample_neg_non_err = s_fp + s_tn
            judge_recall = _safe_div(s_tp, sample_pos_non_err)
            judge_fpr = _safe_div(s_fp, sample_neg_non_err)

            latencies = np.array([float(r["latency_s"]) for r in sample_records], dtype=float)
            mean_lat = round(float(np.mean(latencies)), 4) if len(latencies) else 0.0
            p95_lat = round(float(np.percentile(latencies, 95)), 4) if len(latencies) else 0.0
            p50_lat = round(float(np.percentile(latencies, 50)), 4) if len(latencies) else 0.0
            max_lat = round(float(np.max(latencies)), 4) if len(latencies) else 0.0

            # Deterministic non-judge counts across entire held-out source
            tp_rules = int((rules_df["label"] == 1).sum())
            fp_rules = int((rules_df["label"] == 0).sum())
            fn_allow = int((auto_allow_df["label"] == 1).sum())
            tn_allow = int((auto_allow_df["label"] == 0).sum())
            tp_ml = int((auto_block_df["label"] == 1).sum())
            fp_ml = int((auto_block_df["label"] == 0).sum())

            jb_pos_total = int((judge_band_df["label"] == 1).sum())
            jb_neg_total = int((judge_band_df["label"] == 0).sum())

            # Scale sampled judge results by label to whole held-out judge band.
            # Notice if judge errors occurred (<=5%), fail-closed deployed behavior blocks errors.
            s_pos_all = sum(1 for r in sample_records if r["label"] == 1)
            s_neg_all = sum(1 for r in sample_records if r["label"] == 0)
            s_pos_fc_block = sum(1 for r in sample_records if r["label"] == 1 and (r["is_error"] or r["verdict"] == "block"))
            s_neg_fc_block = sum(1 for r in sample_records if r["label"] == 0 and (r["is_error"] or r["verdict"] == "block"))

            est_jb_tp = (jb_pos_total * (s_pos_fc_block / s_pos_all)) if s_pos_all else 0.0
            est_jb_fn = jb_pos_total - est_jb_tp
            est_jb_fp = (jb_neg_total * (s_neg_fc_block / s_neg_all)) if s_neg_all else 0.0
            est_jb_tn = jb_neg_total - est_jb_fp

            est_tp = tp_rules + tp_ml + est_jb_tp
            est_fp = fp_rules + fp_ml + est_jb_fp
            est_fn = fn_allow + est_jb_fn
            est_tn = tn_allow + est_jb_tn

            est_prec = _safe_div(est_tp, est_tp + est_fp)
            est_rec = _safe_div(est_tp, est_tp + est_fn)
            est_fpr = _safe_div(est_fp, est_fp + est_tn)
            est_bal_acc = (
                round((est_rec + (1.0 - est_fpr)) / 2.0, 4)
                if (est_rec is not None and est_fpr is not None)
                else None
            )

            source_summaries.append(
                {
                    "held_out_source": held_out,
                    "is_estimate": bool(len(judge_band_df) > n_sample),
                    "total_held_out_rows": int(len(ev_df)),
                    "held_out_pos": int((ev_df["label"] == 1).sum()),
                    "held_out_neg": int((ev_df["label"] == 0).sum()),
                    "routing_counts": {
                        "blocked_by_rules": int(len(rules_df)),
                        "ml_auto_allow": int(len(auto_allow_df)),
                        "escalated_to_judge": int(len(judge_band_df)),
                        "ml_auto_block": int(len(auto_block_df)),
                    },
                    "judge_band_totals": {"pos": jb_pos_total, "neg": jb_neg_total},
                    "judge_sample": {
                        "n": n_sample,
                        "pos": s_pos_all,
                        "neg": s_neg_all,
                        "cache_hits": cache_hits,
                        "new_calls": new_calls,
                        "failure_count": n_err,
                        "failure_rate": round(err_rate, 4),
                        "failure_types": err_types,
                        "non_error_counts": {
                            "tp": s_tp,
                            "fp": s_fp,
                            "tn": s_tn,
                            "fn": s_fn,
                        },
                        "recall_non_error": judge_recall,
                        "fpr_non_error": judge_fpr,
                        "latency_seconds": {
                            "mean": mean_lat,
                            "p50": p50_lat,
                            "p95": p95_lat,
                            "max": max_lat,
                        },
                    },
                    "non_judge_actual_counts": {
                        "tp_rules": tp_rules,
                        "fp_rules": fp_rules,
                        "tp_ml": tp_ml,
                        "fp_ml": fp_ml,
                        "tn_allow": tn_allow,
                        "fn_allow": fn_allow,
                    },
                    "full_pipeline_estimate": {
                        "note": (
                            "Exact full evaluation (all judge-band rows judged)"
                            if len(judge_band_df) <= n_sample
                            else f"Estimate: sampled {n_sample}/{len(judge_band_df)} judge-band rows scaled by label"
                        ),
                        "tp": round(est_tp, 2),
                        "fp": round(est_fp, 2),
                        "tn": round(est_tn, 2),
                        "fn": round(est_fn, 2),
                        "precision": est_prec,
                        "recall": est_rec,
                        "fpr": est_fpr,
                        "balanced_accuracy": est_bal_acc,
                    },
                }
            )
            if aborted:
                break

    payload = {
        "dataset_path": str(dataset_path),
        "cache_path": str(cache_path),
        "smoke_test": smoke_safe,
        "judge_config": {
            "backend": "ollama",
            "model": JUDGE_MODEL,
            "timeout_s": JUDGE_TIMEOUT_S,
        },
        "thresholds": {"allow": allow_thr, "block": block_thr},
        "sample_cap": SAMPLE_CAP,
        "seed": SEED,
        "aborted_over_5pct_failure": aborted,
        "abort_reason": abort_reason,
        "sources": source_summaries,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _fmt(v: float | None) -> str:
    return "  N/A " if v is None else f"{v:6.4f}"


def print_summary(payload: dict[str, Any]) -> None:
    print(f"Smoke test: {payload['smoke_test']}")
    if payload["aborted_over_5pct_failure"]:
        print(f"ABORTED: {payload['abort_reason']}")

    print("\n=== Judge Sample Results (Non-Error Recall/FPR, Failures Separate) ===")
    for s in payload["sources"]:
        js = s["judge_sample"]
        lat = js["latency_seconds"]
        ne = js["non_error_counts"]
        print(
            f"{s['held_out_source']:34s} | jb={s['routing_counts']['escalated_to_judge']:3d} "
            f"sample={js['n']:3d} (pos={js['pos']}, neg={js['neg']}) | "
            f"Rec={_fmt(js['recall_non_error'])} FPR={_fmt(js['fpr_non_error'])} "
            f"(TP={ne['tp']} FP={ne['fp']} TN={ne['tn']} FN={ne['fn']}) | "
            f"fail={js['failure_count']} ({js['failure_rate']:.2%}) {js['failure_types']} | "
            f"lat mean={lat['mean']:.4f}s p95={lat['p95']:.4f}s"
        )

    print("\n=== Full Pipeline Estimate (Rules + Classifier + Scaled Judge) ===")
    for s in payload["sources"]:
        fp = s["full_pipeline_estimate"]
        rc = s["routing_counts"]
        print(
            f"{s['held_out_source']:34s} | N={s['total_held_out_rows']:4d} "
            f"routes=(rules={rc['blocked_by_rules']}, ml_allow={rc['ml_auto_allow']}, "
            f"judge={rc['escalated_to_judge']}, ml_block={rc['ml_auto_block']}) | "
            f"Est TP={fp['tp']} FP={fp['fp']} TN={fp['tn']} FN={fp['fn']} | "
            f"P={_fmt(fp['precision'])} R={_fmt(fp['recall'])} FPR={_fmt(fp['fpr'])} BalAcc={_fmt(fp['balanced_accuracy'])} | "
            f"{fp['note']}"
        )


def main() -> None:
    payload = run_evaluation()
    print_summary(payload)


if __name__ == "__main__":
    main()
