"""Cross-source generalisation evaluation strictly within data/train.csv.

Evaluates two cross-source transfer directions using train.csv only (never data/test.csv):
1. Train on jackhhao/jailbreak-classification + generated -> test on deepset/prompt-injections
2. Train on deepset/prompt-injections + generated -> test on jackhhao/jailbreak-classification

For each direction, evaluates the existing TF-IDF + LogisticRegression classifier
configuration with NORMALIZE=off and NORMALIZE=on (scoring max(orig, normalized) just
as app/pipeline.py does), reporting ROC-AUC, precision/recall/FPR at block threshold
0.60, and the share of rows in the judge escalation band [0.15, 0.60].
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import model as model_module
from app.normalize import normalize
from train import NEAR_DUP_SIM_THRESHOLD, TRAIN_PATH, build_near_duplicate_groups, make_classifier_pipeline

DEEPSET_SOURCE = "deepset/prompt-injections"
JACKHHAO_SOURCE = "jackhhao/jailbreak-classification"
GENERATED_SOURCE = "generated"

DEFAULT_BEST_CONFIG: dict[str, Any] = {
    "char_analyzer": "char_wb",
    "c_value": 10.0,
    "min_df": 2,
}
DEFAULT_ALLOW_THRESHOLD = 0.15
DEFAULT_BLOCK_THRESHOLD = 0.60
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "cross_source_eval.json"


@contextmanager
def normalization_mode(enabled: bool) -> Iterator[None]:
    """Temporarily set NORMALIZE=on or NORMALIZE=off and restore afterwards."""
    previous = os.environ.get("NORMALIZE")
    try:
        os.environ["NORMALIZE"] = "on" if enabled else "off"
        yield
    finally:
        if previous is None:
            os.environ.pop("NORMALIZE", None)
        else:
            os.environ["NORMALIZE"] = previous


def _load_classifier_settings() -> tuple[dict[str, Any], float, float]:
    """Load saved classifier hyperparameters and thresholds if present, else use defaults."""
    try:
        artifact = model_module.load_artifact()
        cfg = dict(artifact.get("best_config") or DEFAULT_BEST_CONFIG)
        allow_thr = float(artifact.get("allow_threshold", DEFAULT_ALLOW_THRESHOLD))
        block_thr = float(artifact.get("block_threshold", DEFAULT_BLOCK_THRESHOLD))
        return cfg, allow_thr, block_thr
    except FileNotFoundError:
        return dict(DEFAULT_BEST_CONFIG), DEFAULT_ALLOW_THRESHOLD, DEFAULT_BLOCK_THRESHOLD


def compute_cross_source_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    allow_threshold: float,
    block_threshold: float,
) -> dict[str, Any]:
    """Compute ROC-AUC, precision/recall/FPR at block_threshold, and band shares."""
    y_pred_block = (scores > block_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_block, labels=[0, 1]).ravel()
    neg = int(tn + fp)
    pos = int(tp + fn)

    roc_auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None
    precision = float(precision_score(y_true, y_pred_block, zero_division=0)) if (tp + fp) > 0 else 0.0
    recall = float(recall_score(y_true, y_pred_block, zero_division=0)) if pos > 0 else 0.0
    fpr = float(fp / neg) if neg > 0 else 0.0

    judge_mask = (scores >= allow_threshold) & (scores <= block_threshold)
    allow_mask = scores < allow_threshold
    block_mask = scores > block_threshold
    n = len(scores)

    return {
        "n": int(n),
        "pos": pos,
        "neg": neg,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "roc_auc": None if roc_auc is None else round(roc_auc, 4),
        "precision_at_0_60": round(precision, 4),
        "recall_at_0_60": round(recall, 4),
        "fpr_at_0_60": round(fpr, 4),
        "allow_band_share": round(float(allow_mask.mean()), 4) if n else 0.0,
        "judge_band_share": round(float(judge_mask.mean()), 4) if n else 0.0,
        "block_band_share": round(float(block_mask.mean()), 4) if n else 0.0,
        "allow_band_count": int(allow_mask.sum()),
        "judge_band_count": int(judge_mask.sum()),
        "block_band_count": int(block_mask.sum()),
    }


def score_texts(pipe: Any, texts: list[str], *, use_normalize: bool) -> tuple[np.ndarray, int, int]:
    """Score texts with pipe, taking max(orig, normalized) when use_normalize is True."""
    orig_arr = np.array(texts, dtype=object)
    orig_probs = np.clip(pipe.predict_proba(orig_arr)[:, 1], 0.0, 1.0)
    if not use_normalize:
        return orig_probs, 0, 0

    with normalization_mode(True):
        norm_pairs = [normalize(t) for t in texts]
    norm_texts = [cleaned for cleaned, _ in norm_pairs]
    decoded_count = sum(1 for orig, (cleaned, trace) in zip(texts, norm_pairs) if cleaned != orig or trace)

    changed_indices = [i for i, (orig, cleaned) in enumerate(zip(texts, norm_texts)) if cleaned != orig]
    if not changed_indices:
        return orig_probs, decoded_count, 0

    changed_arr = np.array([norm_texts[i] for i in changed_indices], dtype=object)
    norm_probs = np.clip(pipe.predict_proba(changed_arr)[:, 1], 0.0, 1.0)
    combined = orig_probs.copy()
    raised_count = 0
    for idx, norm_p in zip(changed_indices, norm_probs):
        if norm_p > combined[idx]:
            combined[idx] = norm_p
            raised_count += 1
    return combined, decoded_count, raised_count


def count_cross_source_near_duplicates(df: pd.DataFrame) -> int:
    """Count distinct near-duplicate groups present across both jackhhao and deepset in train.csv."""
    texts = df["text"].astype(str).tolist()
    groups = build_near_duplicate_groups(texts, sim_threshold=NEAR_DUP_SIM_THRESHOLD)
    src = df["source"].astype(str).to_numpy()
    jack_groups = set(groups[src == JACKHHAO_SOURCE].tolist())
    deep_groups = set(groups[src == DEEPSET_SOURCE].tolist())
    return len(jack_groups & deep_groups)


def run_cross_source_evaluation(
    train_path: Path = TRAIN_PATH,
    report_path: Path | None = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run both cross-source train/eval directions with NORMALIZE off and on."""
    df = pd.read_csv(train_path)
    cfg, allow_thr, block_thr = _load_classifier_settings()

    cross_near_dup_groups = count_cross_source_near_duplicates(df)

    directions = [
        (
            "jackhhao_plus_generated_to_deepset",
            [JACKHHAO_SOURCE, GENERATED_SOURCE],
            DEEPSET_SOURCE,
        ),
        (
            "deepset_plus_generated_to_jackhhao",
            [DEEPSET_SOURCE, GENERATED_SOURCE],
            JACKHHAO_SOURCE,
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, train_sources, eval_source in directions:
        tr_df = df[df["source"].isin(train_sources)].reset_index(drop=True)
        ev_df = df[df["source"] == eval_source].reset_index(drop=True)

        pipe = make_classifier_pipeline(**cfg)
        pipe.fit(tr_df["text"].astype(str).to_numpy(dtype=object), tr_df["label"].astype(int).to_numpy())

        y_eval = ev_df["label"].astype(int).to_numpy()
        eval_texts = ev_df["text"].astype(str).tolist()

        for use_norm in (False, True):
            scores, decoded_count, raised_count = score_texts(
                pipe, eval_texts, use_normalize=use_norm
            )
            metrics = compute_cross_source_metrics(
                y_eval,
                scores,
                allow_threshold=allow_thr,
                block_threshold=block_thr,
            )
            results.append(
                {
                    "direction": name,
                    "train_sources": train_sources,
                    "eval_source": eval_source,
                    "train_rows": int(len(tr_df)),
                    "train_pos": int((tr_df["label"] == 1).sum()),
                    "train_neg": int((tr_df["label"] == 0).sum()),
                    "eval_rows": int(len(ev_df)),
                    "normalize": "on" if use_norm else "off",
                    "eval_rows_with_trace_or_change": decoded_count,
                    "eval_rows_score_raised": raised_count,
                    **metrics,
                }
            )

    payload = {
        "train_path": str(train_path),
        "total_train_rows": int(len(df)),
        "classifier_config": cfg,
        "allow_threshold": allow_thr,
        "block_threshold": block_thr,
        "cross_source_near_dup_groups": cross_near_dup_groups,
        "results": results,
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def print_summary(payload: dict[str, Any]) -> None:
    """Print cross-source evaluation summary table verbatim."""
    print(
        f"Cross-source evaluation on {payload['train_path']} "
        f"(N={payload['total_train_rows']}, config={payload['classifier_config']}, "
        f"allow<{payload['allow_threshold']}, block>{payload['block_threshold']}, "
        f"cross-source near-dup groups={payload['cross_source_near_dup_groups']})"
    )
    header = (
        f"{'Direction':35s} | {'Norm':3s} | {'TrN':>4s} | {'EvN':>4s} | "
        f"{'AUC':>6s} | {'Prec@.6':>7s} | {'Rec@.6':>6s} | {'FPR@.6':>6s} | "
        f"{'Judge%':>7s} | {'TP':>3s} {'FP':>3s} {'TN':>3s} {'FN':>3s}"
    )
    print(header)
    print("-" * len(header))
    for r in payload["results"]:
        auc_str = "   N/A" if r["roc_auc"] is None else f"{r['roc_auc']:6.4f}"
        print(
            f"{r['direction']:35s} | {r['normalize']:3s} | {r['train_rows']:4d} | {r['eval_rows']:4d} | "
            f"{auc_str} | {r['precision_at_0_60']:7.4f} | {r['recall_at_0_60']:6.4f} | "
            f"{r['fpr_at_0_60']:6.4f} | {r['judge_band_share']:7.4f} | "
            f"{r['tp']:3d} {r['fp']:3d} {r['tn']:3d} {r['fn']:3d}"
        )


def main() -> None:
    payload = run_cross_source_evaluation()
    print_summary(payload)


if __name__ == "__main__":
    main()
