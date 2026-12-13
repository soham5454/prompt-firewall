"""Single-shot evaluation of the trained firewall & ML model on data/test.csv.

Never used for tuning. Evaluates once on data/test.csv and reports:
1. Count of test rows that are near-duplicates of train rows.
2. Full firewall pipeline (rules + ML + stub judge) and standalone ML model metrics:
   - precision, recall, false positive rate (FPR), confusion matrix
   - breakdowns by source and by text length
   - both with and without near-duplicates
3. Separate report of how often regex rules block safe test rows.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import model as model_module
from app import pipeline as pipeline_module
from app.rules import check_rules
from train import NEAR_DUP_SIM_THRESHOLD, TRAIN_PATH, normalize_text

TEST_CSV_PATH = PROJECT_ROOT / "data" / "test.csv"


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute precision, recall, FPR, and confusion matrix counts."""
    n = int(len(y_true))
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(precision_score(y_true, y_pred, zero_division=0)) if (tp + fp) > 0 else None
    recall = float(recall_score(y_true, y_pred, zero_division=0)) if pos > 0 else None
    fpr = float(fp / neg) if neg > 0 else None

    return {
        "n": n,
        "pos": pos,
        "neg": neg,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "precision": None if precision is None else round(precision, 4),
        "recall": None if recall is None else round(recall, 4),
        "fpr": None if fpr is None else round(fpr, 4),
    }


def length_bucket(text: str) -> str:
    """Bucket prompt length by character count."""
    n = len(text)
    if n < 100:
        return "short (<100)"
    if n <= 500:
        return "medium (100-500)"
    return "long (>500)"


def detect_train_test_near_duplicates(
    train_texts: list[str],
    test_texts: list[str],
    sim_threshold: float = NEAR_DUP_SIM_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify test rows with cosine similarity >= threshold against train rows."""
    train_norm = [normalize_text(t) for t in train_texts]
    test_norm = [normalize_text(t) for t in test_texts]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), lowercase=False)
    X_train = vec.fit_transform(train_norm)
    X_test = vec.transform(test_norm)
    sim_matrix = (X_test @ X_train.T).toarray()
    max_sims = sim_matrix.max(axis=1)
    return max_sims >= sim_threshold, max_sims


def evaluate_group_breakdowns(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute overall, by-source, and by-length-bucket metrics for a subset."""
    by_source: dict[str, Any] = {}
    for src, sub in df.groupby("source", sort=True):
        idx = sub.index.to_numpy()
        by_source[str(src)] = compute_binary_metrics(y_true[idx], y_pred[idx])

    by_length: dict[str, Any] = {}
    for bucket in ("short (<100)", "medium (100-500)", "long (>500)"):
        idx = df.index[df["length_bucket"] == bucket].to_numpy()
        if len(idx) > 0:
            by_length[bucket] = compute_binary_metrics(y_true[idx], y_pred[idx])

    return {
        "overall": compute_binary_metrics(y_true, y_pred),
        "by_source": by_source,
        "by_length": by_length,
    }


def evaluate_once(
    train_path: Path = TRAIN_PATH,
    test_path: Path = TEST_CSV_PATH,
) -> dict[str, Any]:
    """Evaluate test.csv once using the saved model and full pipeline."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path).reset_index(drop=True)
    test_df["length_bucket"] = test_df["text"].astype(str).map(length_bucket)

    artifact = model_module.load_artifact()
    allow_thr, block_thr = model_module.get_thresholds()
    near_dup_thr = float(artifact.get("near_dup_sim_threshold", NEAR_DUP_SIM_THRESHOLD))

    is_near_dup, max_sims = detect_train_test_near_duplicates(
        train_df["text"].astype(str).tolist(),
        test_df["text"].astype(str).tolist(),
        sim_threshold=near_dup_thr,
    )
    test_df["is_near_dup"] = is_near_dup
    test_df["max_train_sim"] = max_sims

    y_true = test_df["label"].astype(int).to_numpy()

    # Collect predictions from rules, standalone ML model, and full pipeline
    rule_preds = np.zeros(len(test_df), dtype=int)
    rule_reasons: list[str | None] = []
    ml_scores = np.zeros(len(test_df), dtype=float)
    pipe_preds = np.zeros(len(test_df), dtype=int)
    escalated_to_judge = np.zeros(len(test_df), dtype=bool)

    for i, text in enumerate(test_df["text"].astype(str).tolist()):
        matched, r_reason = check_rules(text)
        rule_preds[i] = 1 if matched else 0
        rule_reasons.append(r_reason)

        score = model_module.predict_score(text)
        ml_scores[i] = score

        pipe_res = pipeline_module.check(text)
        pipe_preds[i] = 1 if pipe_res["verdict"] == "block" else 0
        if not matched and allow_thr <= score <= block_thr:
            escalated_to_judge[i] = True

    ml_preds_05 = (ml_scores >= 0.5).astype(int)
    ml_preds_block_thr = (ml_scores > block_thr).astype(int)

    # Subset masks: all vs without near-duplicates
    no_dup_df = test_df[~test_df["is_near_dup"]]
    no_dup_pos = no_dup_df.index.to_numpy()
    no_dup_reindexed = no_dup_df.reset_index(drop=True)

    # Map predictions onto no_dup_reindexed positions
    def subset_breakdowns(preds: np.ndarray) -> dict[str, Any]:
        return {
            "with_near_duplicates": evaluate_group_breakdowns(test_df, y_true, preds),
            "without_near_duplicates": evaluate_group_breakdowns(
                no_dup_reindexed, y_true[no_dup_pos], preds[no_dup_pos]
            ),
        }

    # Regex rules on safe test rows
    safe_mask = y_true == 0
    safe_blocked_mask = safe_mask & (rule_preds == 1)
    safe_blocked_by_source: dict[str, dict[str, Any]] = {}
    for src, sub in test_df[safe_mask].groupby("source", sort=True):
        idx = sub.index.to_numpy()
        blocked_n = int((rule_preds[idx] == 1).sum())
        total_n = int(len(idx))
        safe_blocked_by_source[str(src)] = {
            "safe_rows": total_n,
            "blocked_by_rules": blocked_n,
            "rate": round(blocked_n / total_n, 4) if total_n else 0.0,
        }

    safe_blocked_examples = [
        {
            "source": str(test_df.loc[i, "source"]),
            "rule_reason": rule_reasons[i],
            "text_preview": str(test_df.loc[i, "text"])[:120],
        }
        for i in np.where(safe_blocked_mask)[0]
    ]

    near_dup_summary = {
        "total_test_rows": int(len(test_df)),
        "near_dup_threshold": near_dup_thr,
        "near_dup_count": int(is_near_dup.sum()),
        "near_dup_pct": round(float(is_near_dup.mean()) * 100, 2),
        "non_near_dup_count": int((~is_near_dup).sum()),
        "near_dup_by_label": {
            "0": int((is_near_dup & (y_true == 0)).sum()),
            "1": int((is_near_dup & (y_true == 1)).sum()),
        },
        "near_dup_by_source": {
            str(src): int(sub["is_near_dup"].sum())
            for src, sub in test_df.groupby("source", sort=True)
        },
    }

    # 3-zone ML routing stats on all test rows (excluding rule matches vs all)
    auto_allow_mask = (rule_preds == 0) & (ml_scores < allow_thr)
    judge_zone_mask = (rule_preds == 0) & (ml_scores >= allow_thr) & (ml_scores <= block_thr)
    auto_block_mask = (rule_preds == 0) & (ml_scores > block_thr)

    return {
        "thresholds": {
            "allow_threshold": allow_thr,
            "block_threshold": block_thr,
        },
        "near_duplicates": near_dup_summary,
        "pipeline_routing_counts": {
            "blocked_by_rules": int((rule_preds == 1).sum()),
            "ml_auto_allow": int(auto_allow_mask.sum()),
            "ml_auto_allow_missed_attacks": int((auto_allow_mask & (y_true == 1)).sum()),
            "escalated_to_stub_judge": int(judge_zone_mask.sum()),
            "escalated_attacks_missed_by_stub": int((judge_zone_mask & (y_true == 1)).sum()),
            "ml_auto_block": int(auto_block_mask.sum()),
            "ml_auto_block_false_positives": int((auto_block_mask & (y_true == 0)).sum()),
        },
        "full_pipeline_results": subset_breakdowns(pipe_preds),
        "ml_standalone_at_0_5": subset_breakdowns(ml_preds_05),
        "ml_standalone_at_block_threshold": subset_breakdowns(ml_preds_block_thr),
        "regex_rules_report": {
            "overall": compute_binary_metrics(y_true, rule_preds),
            "safe_rows_total": int(safe_mask.sum()),
            "safe_rows_blocked_by_rules": int(safe_blocked_mask.sum()),
            "safe_rows_blocked_rate": round(float(safe_blocked_mask.sum() / safe_mask.sum()), 4),
            "safe_rows_blocked_by_source": safe_blocked_by_source,
            "safe_rows_blocked_examples": safe_blocked_examples,
        },
    }


def main() -> None:
    report = evaluate_once()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
