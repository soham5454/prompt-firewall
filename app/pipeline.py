"""Firewall orchestration pipeline: rules -> ML score -> LLM judge."""

from typing import Any

from app import judge as judge_module
from app import model as model_module
from app.judge import judge
from app.model import predict_score
from app.rules import check_rules

LOW_RISK_THRESHOLD = 0.3
HIGH_RISK_THRESHOLD = 0.8

# TODO(Backend): Make thresholds overridable via environment variables (.env) if needed.


def _is_model_stub_active() -> bool:
    return bool(
        getattr(model_module, "IS_STUB", False)
        and predict_score is model_module.predict_score
    )


def _is_judge_stub_active() -> bool:
    return bool(
        getattr(judge_module, "IS_STUB", False)
        and judge is judge_module.judge
    )


def get_thresholds() -> tuple[float, float]:
    """Return active (allow_threshold, block_threshold) from the trained model or defaults."""
    if predict_score is model_module.predict_score and not getattr(model_module, "IS_STUB", False):
        return model_module.get_thresholds()
    return LOW_RISK_THRESHOLD, HIGH_RISK_THRESHOLD


def check(text: str) -> dict[str, Any]:
    """Inspect input text and return a firewall verdict payload.

    Decision flow:
        1. Regex rules (`check_rules`): match => immediate 'block' (score 1.0).
        2. ML score (`predict_score`):
           - score < allow_threshold => 'allow'
           - score > block_threshold => 'block'
           - allow_threshold <= score <= block_threshold => escalate to `judge(text)`

    Returns:
        dict: {"verdict": "allow" | "block", "score": float, "reason": str, "layer": str}
    """
    if not isinstance(text, str):
        raise ValueError("Input 'text' must be a string.")

    matched, rule_reason = check_rules(text)
    if matched:
        return {
            "verdict": "block",
            "score": 1.0,
            "reason": rule_reason or "Blocked by regex rule match.",
            "layer": "rules",
        }

    allow_threshold, block_threshold = get_thresholds()
    score = max(0.0, min(1.0, float(predict_score(text))))
    model_stub = _is_model_stub_active()

    if score < allow_threshold:
        reason = f"Allowed by ML classifier (score {score:.2f} < {allow_threshold:.2f})."
        if model_stub:
            reason = f"{reason} Note: {model_module.STUB_REASON}"
        return {
            "verdict": "allow",
            "score": score,
            "reason": reason,
            "layer": "classifier",
        }

    if score > block_threshold:
        reason = f"Blocked by ML classifier (score {score:.2f} > {block_threshold:.2f})."
        if model_stub:
            reason = f"{reason} Note: {model_module.STUB_REASON}"
        return {
            "verdict": "block",
            "score": score,
            "reason": reason,
            "layer": "classifier",
        }

    judge_result = judge(text)
    verdict = judge_result.get("verdict")
    if verdict not in {"allow", "block"}:
        raise ValueError(f"Invalid verdict from judge: {verdict!r}")

    reason = str(judge_result.get("reason", ""))
    if model_stub and _is_judge_stub_active():
        reason = f"{reason} (ML score {score:.2f} is also a stub and is not real yet.)"

    return {
        "verdict": verdict,
        "score": score,
        "reason": reason,
        "layer": "judge",
    }
