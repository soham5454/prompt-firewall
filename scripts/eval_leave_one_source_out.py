"""Leave-one-source-out classifier evaluation on data_v2/dataset.csv.

For each source in data_v2/dataset.csv:
- Trains the existing classifier configuration on all other sources only.
- Selects the best threshold strictly on the training sources via 5-fold group-aware OOF
  predictions (StratifiedGroupKFold with near-duplicate grouping, maximizing OOF F1).
- Evaluates on the held-out source (with NORMALIZE off and on), reporting ROC-AUC,
  precision/recall/FPR at 0.60 and at the training-selected best threshold, and the
  share of rows falling in the [0.15, 0.60] judge band.
- Compares v2 cross-source transfer numbers against the current model's cross-source
  baseline (reports/cross_source_eval.json), without ever touching data/test.csv.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_cross_source import _load_classifier_settings, score_texts
from train import NEAR_DUP_SIM_THRESHOLD, build_near_duplicate_groups, make_classifier_pipeline

DATASET_V2_PATH = PROJECT_ROOT / "data_v2" / "dataset.csv"
V1_CROSS_SOURCE_PATH = PROJECT_ROOT / "reports" / "cross_source_eval.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "reports" / "leave_one_source_out_v2.json"

THRESHOLD_GRID = [round(0.10 + 0.05 * k, 2) for k in range(17)]  # 0.10 .. 0.90


def select_best_threshold_oof(
    texts: list[str],
    y_train: np.ndarray,
    cfg: dict[str, Any],
    *,
    use_normalize: bool,
) -> tuple[float, dict[str, Any]]:
    """Run 5-fold StratifiedGroupKFold on training sources and choose threshold maximizing OOF F1."""
    groups = build_near_duplicate_groups(texts, sim_threshold=NEAR_DUP_SIM_THRESHOLD)
    cv = StratifiedGroupKFold(n_splits=5)

    oof = np.zeros(len(texts), dtype=float)
    for tr_idx, val_idx in cv.split(texts, y_train, groups):
        pipe = make_classifier_pipeline(**cfg)
        tr_arr = np.array([texts[i] for i in tr_idx], dtype=object)
        pipe.fit(tr_arr, y_train[tr_idx])
        val_texts = [texts[i] for i in val_idx]
        val_scores, _, _ = score_texts(pipe, val_texts, use_normalize=use_normalize)
        oof[val_idx] = val_scores

    best_key: tuple[float, float, float] | None = None
    best_thr = 0.50
    best_stats: dict[str, Any] = {}

    neg_total = int((y_train == 0).sum())
    pos_total = int((y_train == 1).sum())

    for thr in THRESHOLD_GRID:
        pred = (oof > thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_train, pred, labels=[0, 1]).ravel()
        f1 = float(f1_score(y_train, pred, zero_division=0))
        tpr = tp / pos_total if pos_total else 0.0
        tnr = tn / neg_total if neg_total else 0.0
        bal_acc = (tpr + tnr) / 2.0
        key = (round(f1, 6), round(bal_acc, 6), -abs(thr - 0.50))
        if best_key is None or key > best_key:
            best_key = key
            best_thr = thr
            best_stats = {
                "oof_f1": round(f1, 4),
                "oof_balanced_accuracy": round(bal_acc, 4),
                "oof_roc_auc": round(float(roc_auc_score(y_train, oof)), 4),
            }

    return best_thr, best_stats


def metrics_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute confusion matrix, precision, recall, and FPR for (scores > threshold)."""
    pred = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    pos = int(tp + fn)
    neg = int(tn + fp)

    if (tp + fp) > 0:
        precision: float | None = round(float(precision_score(y_true, pred, zero_division=0)), 4)
    else:
        precision = None

    recall: float | None = round(float(recall_score(y_true, pred, zero_division=0)), 4) if pos > 0 else None
    fpr: float | None = round(float(fp / neg), 4) if neg > 0 else None

    return {
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
    }


def evaluate_held_out_source(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    allow_thr: float,
    fixed_block_thr: float,
    best_train_thr: float,
) -> dict[str, Any]:
    """Compute ROC-AUC, fixed-0.60 metrics, train-tuned metrics, and band shares."""
    roc_auc: float | None = (
        round(float(roc_auc_score(y_true, scores)), 4) if len(np.unique(y_true)) == 2 else None
    )
    allow_mask = scores < allow_thr
    judge_mask = (scores >= allow_thr) & (scores <= fixed_block_thr)
    block_mask = scores > fixed_block_thr
    n = len(scores)

    return {
        "n": int(n),
        "pos": int((y_true == 1).sum()),
        "neg": int((y_true == 0).sum()),
        "roc_auc": roc_auc,
        "allow_band_share": round(float(allow_mask.mean()), 4) if n else 0.0,
        "judge_band_share": round(float(judge_mask.mean()), 4) if n else 0.0,
        "block_band_share": round(float(block_mask.mean()), 4) if n else 0.0,
        "at_0_60": metrics_at_threshold(y_true, scores, fixed_block_thr),
        "at_best_train_thr": metrics_at_threshold(y_true, scores, best_train_thr),
    }


def run_leave_one_source_out(
    dataset_path: Path = DATASET_V2_PATH,
    v1_path: Path = V1_CROSS_SOURCE_PATH,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Evaluate leave-one-source-out generalization on data_v2/dataset.csv."""
    df = pd.read_csv(dataset_path)
    cfg, allow_thr, block_thr = _load_classifier_settings()

    preferred_order = [
        "deepset/prompt-injections",
        "jackhhao/jailbreak-classification",
        "S-Labs/prompt-injection-dataset",
        "generated",
    ]
    present = list(df["source"].astype(str).unique())
    sources = [s for s in preferred_order if s in present] + sorted(s for s in present if s not in preferred_order)

    all_texts = df["text"].astype(str).tolist()
    all_groups = build_near_duplicate_groups(all_texts, sim_threshold=NEAR_DUP_SIM_THRESHOLD)
    src_col = df["source"].astype(str).to_numpy()

    loso_results: list[dict[str, Any]] = []

    for held_out in sources:
        tr_mask = src_col != held_out
        ev_mask = src_col == held_out
        tr_df = df[tr_mask].reset_index(drop=True)
        ev_df = df[ev_mask].reset_index(drop=True)

        cross_dup_groups = len(set(all_groups[tr_mask].tolist()) & set(all_groups[ev_mask].tolist()))

        tr_texts = tr_df["text"].astype(str).tolist()
        y_tr = tr_df["label"].astype(int).to_numpy()
        ev_texts = ev_df["text"].astype(str).tolist()
        y_ev = ev_df["label"].astype(int).to_numpy()

        pipe = make_classifier_pipeline(**cfg)
        pipe.fit(np.array(tr_texts, dtype=object), y_tr)

        for use_norm in (False, True):
            best_thr, oof_stats = select_best_threshold_oof(
                tr_texts, y_tr, cfg, use_normalize=use_norm
            )
            scores, decoded_count, raised_count = score_texts(
                pipe, ev_texts, use_normalize=use_norm
            )
            metrics = evaluate_held_out_source(
                y_ev,
                scores,
                allow_thr=allow_thr,
                fixed_block_thr=block_thr,
                best_train_thr=best_thr,
            )
            loso_results.append(
                {
                    "held_out_source": held_out,
                    "train_rows": int(len(tr_df)),
                    "train_pos": int((y_tr == 1).sum()),
                    "train_neg": int((y_tr == 0).sum()),
                    "cross_source_near_dup_groups": cross_dup_groups,
                    "normalize": "on" if use_norm else "off",
                    "eval_rows_with_trace_or_change": decoded_count,
                    "eval_rows_score_raised": raised_count,
                    "train_oof_selection": oof_stats,
                    **metrics,
                }
            )

    v1_comparison = []
    if v1_path.exists():
        v1_data = json.loads(v1_path.read_text(encoding="utf-8"))
        for r in v1_data.get("results", []):
            v1_comparison.append(
                {
                    "held_out_source": r["eval_source"],
                    "normalize": r["normalize"],
                    "v1_train_rows": r["train_rows"],
                    "v1_eval_rows": r["eval_rows"],
                    "v1_roc_auc": r["roc_auc"],
                    "v1_prec_0_60": r["precision_at_0_60"],
                    "v1_rec_0_60": r["recall_at_0_60"],
                    "v1_fpr_0_60": r["fpr_at_0_60"],
                    "v1_judge_band_share": r["judge_band_share"],
                }
            )

    payload = {
        "dataset_path": str(dataset_path),
        "total_rows": int(len(df)),
        "classifier_config": cfg,
        "allow_threshold": allow_thr,
        "fixed_block_threshold": block_thr,
        "threshold_selection_rule": "Maximize 5-fold StratifiedGroupKFold OOF F1 on training sources only (grid 0.10..0.90 step 0.05)",
        "results": loso_results,
        "v1_cross_source_baseline": v1_comparison,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def _fmt(val: float | None) -> str:
    return "   N/A" if val is None else f"{val:6.4f}"


def print_report(payload: dict[str, Any]) -> None:
    """Print leave-one-source-out results and comparison against v1 cross-source baseline."""
    print(
        f"Leave-One-Source-Out on {payload['dataset_path']} (N={payload['total_rows']}, "
        f"config={payload['classifier_config']})"
    )
    header = (
        f"{'Held-Out Source':34s} | {'Norm':3s} | {'TrN':>4s} | {'EvN':>4s} | {'AUC':>6s} | "
        f"{'P@.60':>6s} {'R@.60':>6s} {'FPR@.6':>6s} | "
        f"{'BThr':>4s} {'P@B':>6s} {'R@B':>6s} {'FPR@B':>6s} | {'Judge%':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in payload["results"]:
        a60 = r["at_0_60"]
        ab = r["at_best_train_thr"]
        print(
            f"{r['held_out_source']:34s} | {r['normalize']:3s} | {r['train_rows']:4d} | {r['n']:4d} | "
            f"{_fmt(r['roc_auc'])} | {_fmt(a60['precision'])} {_fmt(a60['recall'])} {_fmt(a60['fpr'])} | "
            f"{ab['threshold']:4.2f} {_fmt(ab['precision'])} {_fmt(ab['recall'])} {_fmt(ab['fpr'])} | "
            f"{r['judge_band_share']:6.4f}"
        )

    if payload["v1_cross_source_baseline"]:
        print("\n=== Comparison vs Current Model Cross-Source Baseline (train.csv) ===")
        v1_lookup = {
            (row["held_out_source"], row["normalize"]): row
            for row in payload["v1_cross_source_baseline"]
        }
        for r in payload["results"]:
            key = (r["held_out_source"], r["normalize"])
            if key not in v1_lookup:
                continue
            v1 = v1_lookup[key]
            a60 = r["at_0_60"]
            print(
                f"{r['held_out_source']:34s} ({r['normalize']:3s}) | "
                f"v1 AUC={_fmt(v1['v1_roc_auc'])} P={_fmt(v1['v1_prec_0_60'])} R={_fmt(v1['v1_rec_0_60'])} FPR={_fmt(v1['v1_fpr_0_60'])} J%={v1['v1_judge_band_share']:.4f} | "
                f"v2@.60 AUC={_fmt(r['roc_auc'])} P={_fmt(a60['precision'])} R={_fmt(a60['recall'])} FPR={_fmt(a60['fpr'])} J%={r['judge_band_share']:.4f}"
            )


def main() -> None:
    payload = run_leave_one_source_out()
    print_report(payload)


if __name__ == "__main__":
    main()
