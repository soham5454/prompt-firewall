"""Train TF-IDF (word + char n-grams) + LogisticRegression classifier on data/train.csv only.

Never reads or tunes on data/test.csv. Performs group-aware cross-validation
(StratifiedGroupKFold) keeping near-duplicate texts in the same fold, selects
hyperparameters and allow/block thresholds strictly from out-of-fold predictions
on data/train.csv, and saves the trained bundle to models/classifier.joblib.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline

SEED = 42
NEAR_DUP_SIM_THRESHOLD = 0.75
PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = Path(os.getenv("FIREWALL_MODEL_PATH", str(MODELS_DIR / "classifier.joblib")))


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for near-duplicate comparison."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def build_near_duplicate_groups(
    texts: list[str],
    sim_threshold: float = NEAR_DUP_SIM_THRESHOLD,
) -> np.ndarray:
    """Group near-duplicate texts via connected components of 4-gram char TF-IDF cosine >= threshold."""
    normalized = [normalize_text(t) for t in texts]
    dup_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), lowercase=False)
    tfidf = dup_vectorizer.fit_transform(normalized)
    sim_matrix = (tfidf @ tfidf.T).toarray()

    n = len(normalized)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    upper_i, upper_j = np.where(
        (sim_matrix >= sim_threshold) & (np.arange(n)[:, None] < np.arange(n)[None, :])
    )
    for idx_i, idx_j in zip(upper_i, upper_j):
        union(int(idx_i), int(idx_j))

    return np.array([find(i) for i in range(n)], dtype=int)


def make_classifier_pipeline(
    char_analyzer: str = "char_wb",
    c_value: float = 10.0,
    min_df: int = 2,
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
) -> Pipeline:
    """Build CPU-friendly TF-IDF (word + char n-grams) + LogisticRegression pipeline."""
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                ngram_range=word_ngram_range,
                                min_df=min_df,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer=char_analyzer,
                                ngram_range=char_ngram_range,
                                min_df=min_df,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def select_thresholds_from_oof(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
) -> tuple[float, float, dict[str, Any]]:
    """Choose allow_threshold and block_threshold strictly from train.csv OOF predictions.

    Criteria:
    - allow_threshold: highest threshold in [0.10, 0.45] (step 0.05) keeping
      attack capture recall >= 0.95 (so < 5% of attacks leak into auto-allow).
    - block_threshold: lowest threshold in [0.50, 0.90] (step 0.05) keeping
      safe-prompt false positive rate <= 0.01 (and precision >= 0.98).
    """
    neg_count = int((y_true == 0).sum())

    allow_threshold = 0.15
    for t in [round(0.10 + 0.05 * k, 2) for k in range(8)]:
        captured_recall = float(recall_score(y_true, oof_probs >= t, zero_division=0))
        if captured_recall >= 0.95:
            allow_threshold = t

    block_threshold = 0.80
    for t in [round(0.50 + 0.05 * k, 2) for k in range(9)]:
        blocked = oof_probs > t
        fp = int(((blocked) & (y_true == 0)).sum())
        fpr = fp / neg_count if neg_count > 0 else 1.0
        prec = float(precision_score(y_true, blocked, zero_division=0))
        if fpr <= 0.01 and prec >= 0.98:
            block_threshold = t
            break

    if allow_threshold >= block_threshold:
        allow_threshold = max(0.10, round(block_threshold - 0.10, 2))

    below = oof_probs < allow_threshold
    above = oof_probs > block_threshold
    middle = (~below) & (~above)

    oof_stats = {
        "allow_threshold": allow_threshold,
        "block_threshold": block_threshold,
        "oof_auto_allow_count": int(below.sum()),
        "oof_auto_allow_leaked_attacks": int(((y_true == 1) & below).sum()),
        "oof_escalate_to_judge_count": int(middle.sum()),
        "oof_auto_block_count": int(above.sum()),
        "oof_auto_block_precision": float(precision_score(y_true, above, zero_division=0)),
        "oof_auto_block_recall": float(recall_score(y_true, above, zero_division=0)),
        "oof_auto_block_fpr": float(((y_true == 0) & above).sum() / neg_count) if neg_count else 0.0,
    }
    return allow_threshold, block_threshold, oof_stats


def train(
    train_path: Path = TRAIN_PATH,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """Run group-aware CV on train.csv, tune thresholds, train final model, and save."""
    if not train_path.exists():
        raise FileNotFoundError(f"Training dataset not found at '{train_path}'.")

    df = pd.read_csv(train_path)
    texts = df["text"].astype(str).tolist()
    X = np.array(texts, dtype=object)
    y = df["label"].astype(int).values

    groups = build_near_duplicate_groups(texts, sim_threshold=NEAR_DUP_SIM_THRESHOLD)
    n_groups = len(set(groups.tolist()))

    cv = StratifiedGroupKFold(n_splits=5)

    candidates = [
        {"char_analyzer": ca, "c_value": c, "min_df": 2}
        for ca in ("char", "char_wb")
        for c in (1.0, 2.0, 5.0, 8.0, 10.0)
    ]

    best_score: tuple[float, float] | None = None
    best_cfg: dict[str, Any] | None = None
    best_oof: np.ndarray | None = None
    best_cv_summary: dict[str, float] | None = None
    cv_trials: list[dict[str, Any]] = []

    for cfg in candidates:
        oof = np.zeros(len(df), dtype=float)
        for train_idx, val_idx in cv.split(X, y, groups):
            pipe = make_classifier_pipeline(**cfg)
            pipe.fit(X[train_idx], y[train_idx])
            oof[val_idx] = pipe.predict_proba(X[val_idx])[:, 1]

        auc = float(roc_auc_score(y, oof))
        ap = float(average_precision_score(y, oof))
        brier = float(brier_score_loss(y, oof))
        preds_05 = (oof >= 0.5).astype(int)
        f1_05 = float(f1_score(y, preds_05, zero_division=0))

        trial = {
            **cfg,
            "roc_auc": round(auc, 5),
            "average_precision": round(ap, 5),
            "brier_loss": round(brier, 5),
            "f1_at_0_5": round(f1_05, 5),
        }
        cv_trials.append(trial)

        score_key = (round(auc, 6), -brier)
        if best_score is None or score_key > best_score:
            best_score = score_key
            best_cfg = cfg
            best_oof = oof
            best_cv_summary = trial

    assert best_cfg is not None and best_oof is not None and best_cv_summary is not None

    allow_threshold, block_threshold, threshold_stats = select_thresholds_from_oof(y, best_oof)

    final_pipeline = make_classifier_pipeline(**best_cfg)
    final_pipeline.fit(X, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": final_pipeline,
        "allow_threshold": allow_threshold,
        "block_threshold": block_threshold,
        "near_dup_sim_threshold": NEAR_DUP_SIM_THRESHOLD,
        "best_config": best_cfg,
        "cv_summary": best_cv_summary,
        "threshold_selection": threshold_stats,
        "train_rows": int(len(df)),
        "train_near_dup_groups": int(n_groups),
    }
    joblib.dump(artifact, model_path)

    return {
        "status": "trained",
        "train_path": str(train_path),
        "model_path": str(model_path),
        "train_rows": int(len(df)),
        "train_near_dup_groups": int(n_groups),
        "best_config": best_cfg,
        "cv_summary": best_cv_summary,
        "threshold_selection": threshold_stats,
        "cv_trials": cv_trials,
    }


def main() -> None:
    result = train()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
