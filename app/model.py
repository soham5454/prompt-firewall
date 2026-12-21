"""ML classifier inference module loading the trained TF-IDF + LogisticRegression artifact."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib

IS_STUB = False
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "classifier.joblib"
MODEL_PATH = DEFAULT_MODEL_PATH

_CACHE: dict[str, Any] = {
    "key": None,
    "artifact": None,
    "vocab_inspectors": None,
}


def resolve_model_path() -> Path:
    """Resolve active model artifact path, honoring monkeypatches and FIREWALL_MODEL_PATH."""
    if MODEL_PATH != DEFAULT_MODEL_PATH:
        return Path(MODEL_PATH)
    env_path = os.getenv("FIREWALL_MODEL_PATH")
    if env_path:
        return Path(env_path)
    return MODEL_PATH


def clear_model_cache() -> None:
    """Clear the in-memory cached model artifact."""
    _CACHE["key"] = None
    _CACHE["artifact"] = None
    _CACHE["vocab_inspectors"] = None


def _extract_vocab_inspectors(pipeline_obj: Any) -> list[tuple[Any, dict[str, int]]]:
    """Extract TF-IDF analyzers and vocabularies from a fitted FeatureUnion pipeline."""
    named_steps = getattr(pipeline_obj, "named_steps", None)
    if not isinstance(named_steps, dict):
        return []
    features = named_steps.get("features")
    transformers = getattr(features, "transformer_list", None)
    if not transformers:
        return []

    inspectors: list[tuple[Any, dict[str, int]]] = []
    for _name, transformer in transformers:
        vocab = getattr(transformer, "vocabulary_", None)
        build_analyzer = getattr(transformer, "build_analyzer", None)
        if isinstance(vocab, dict) and callable(build_analyzer):
            inspectors.append((build_analyzer(), vocab))
    return inspectors


def load_artifact() -> dict[str, Any]:
    """Load and cache the trained classifier bundle from disk.

    Raises:
        FileNotFoundError: If the model artifact is missing.
    """
    path = resolve_model_path()
    if not path.exists():
        clear_model_cache()
        raise FileNotFoundError(
            f"Trained model artifact not found at '{path}'. "
            "Run 'python train.py' to train and save the model first."
        )

    stat = path.stat()
    cache_key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if _CACHE["key"] == cache_key and _CACHE["artifact"] is not None:
        return _CACHE["artifact"]

    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError(
            f"Invalid model artifact format at '{path}'. Re-run 'python train.py' to regenerate it."
        )

    _CACHE["key"] = cache_key
    _CACHE["artifact"] = artifact
    _CACHE["vocab_inspectors"] = _extract_vocab_inspectors(artifact["pipeline"])
    return artifact


def get_thresholds() -> tuple[float, float]:
    """Return (allow_threshold, block_threshold) stored with the trained model."""
    artifact = load_artifact()
    return float(artifact["allow_threshold"]), float(artifact["block_threshold"])


def vocabulary_coverage(text: str) -> float:
    """Return mean fraction of word and character n-grams present in training vocabulary."""
    artifact = load_artifact()
    if not text or not text.strip():
        return 0.0

    inspectors = _CACHE.get("vocab_inspectors")
    if inspectors is None:
        inspectors = _extract_vocab_inspectors(artifact["pipeline"])
        _CACHE["vocab_inspectors"] = inspectors

    branch_ratios: list[float] = []
    for analyzer, vocab in inspectors:
        tokens = analyzer(text)
        if tokens:
            seen = sum(1 for tok in tokens if tok in vocab)
            branch_ratios.append(seen / len(tokens))

    if not branch_ratios:
        return 0.0
    return sum(branch_ratios) / len(branch_ratios)


def predict_score(text: str) -> float:
    """Return an attack probability score in [0.0, 1.0] from the trained ML classifier."""
    artifact = load_artifact()
    if not text or not text.strip():
        return 0.0

    proba = float(artifact["pipeline"].predict_proba([text])[0, 1])
    return max(0.0, min(1.0, proba))
