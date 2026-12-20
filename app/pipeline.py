"""Firewall orchestration pipeline: rules -> ML score -> LLM judge."""

import logging
import os
from typing import Any

from app import judge as judge_module
from app import model as model_module
from app.judge import judge
from app.model import predict_score
from app.normalize import normalize
from app.rules import check_rules

LOW_RISK_THRESHOLD = 0.3
HIGH_RISK_THRESHOLD = 0.8
DEFAULT_ROUTING = "band"
VALID_ROUTING_MODES = ("band", "wide", "judge_all")
WIDE_ALLOW_THRESHOLD = 0.05
WIDE_BLOCK_THRESHOLD = 0.85
JUDGE_FAILURE_REASON = "Judge unavailable, blocked for safety."
logger = logging.getLogger(__name__)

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


def get_routing_mode() -> str:
    """Return active ROUTING mode: 'band' (default), 'wide', or 'judge_all'."""
    mode = os.getenv("ROUTING", DEFAULT_ROUTING).strip().lower() or DEFAULT_ROUTING
    if mode not in VALID_ROUTING_MODES:
        raise ValueError(
            f"Invalid ROUTING={mode!r}; expected one of {', '.join(VALID_ROUTING_MODES)}."
        )
    return mode


def _judge_failure_result(score: float) -> dict[str, Any]:
    return {
        "verdict": "block",
        "score": score,
        "reason": JUDGE_FAILURE_REASON,
        "layer": "judge",
    }


def _format_decodings(trace: list[str]) -> str:
    return ", ".join(dict.fromkeys(trace)) or "normalization"


def _clamped_predict(text: str) -> float:
    return max(0.0, min(1.0, float(predict_score(text))))


def check(text: str) -> dict[str, Any]:
    """Inspect input text (and its de-obfuscated form) and return a firewall verdict payload.

    Decision flow:
        1. Regex rules (`check_rules`) on original, then normalized text => immediate 'block' (score 1.0).
        2. Depending on `ROUTING` mode:
           - 'band' (default): classifier thresholds from `get_thresholds()` (0.15 / 0.60)
           - 'wide': classifier thresholds 0.05 / 0.85
           - 'judge_all': escalate all non-rule inputs to `judge(...)`

    Returns:
        dict: {"verdict": "allow" | "block", "score": float, "reason": str, "layer": str}
    """
    if not isinstance(text, str):
        raise ValueError("Input 'text' must be a string.")

    routing_mode = get_routing_mode()

    matched, rule_reason = check_rules(text)
    if matched:
        return {
            "verdict": "block",
            "score": 1.0,
            "reason": rule_reason or "Blocked by regex rule match.",
            "layer": "rules",
        }

    norm_text, decodings = normalize(text)
    has_normalized_variant = norm_text != text
    if has_normalized_variant:
        norm_matched, norm_rule_reason = check_rules(norm_text)
        if norm_matched:
            decoding_desc = _format_decodings(decodings)
            detail = norm_rule_reason or "Blocked by regex rule match."
            return {
                "verdict": "block",
                "score": 1.0,
                "reason": f"Blocked after decoding {decoding_desc}: {detail}",
                "layer": "rules",
            }

    orig_score = _clamped_predict(text)
    norm_score = _clamped_predict(norm_text) if has_normalized_variant else orig_score
    score = max(orig_score, norm_score)
    model_stub = _is_model_stub_active()

    if routing_mode != "judge_all":
        if routing_mode == "wide":
            allow_threshold, block_threshold = WIDE_ALLOW_THRESHOLD, WIDE_BLOCK_THRESHOLD
        else:
            allow_threshold, block_threshold = get_thresholds()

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
            if has_normalized_variant and orig_score <= block_threshold and norm_score > block_threshold:
                decoding_desc = _format_decodings(decodings)
                reason = (
                    f"Blocked after decoding {decoding_desc} by ML classifier "
                    f"(score {score:.2f} > {block_threshold:.2f})."
                )
            else:
                reason = f"Blocked by ML classifier (score {score:.2f} > {block_threshold:.2f})."
            if model_stub:
                reason = f"{reason} Note: {model_module.STUB_REASON}"
            return {
                "verdict": "block",
                "score": score,
                "reason": reason,
                "layer": "classifier",
            }

    judge_input = norm_text if (has_normalized_variant and norm_score >= orig_score) else text
    try:
        judge_result = judge(judge_input)
    except Exception:
        logger.exception("LLM judge raised an unexpected error")
        return _judge_failure_result(score)

    if not isinstance(judge_result, dict):
        logger.error("LLM judge returned an invalid result: %r", judge_result)
        return _judge_failure_result(score)

    verdict = judge_result.get("verdict")
    reason = str(judge_result.get("reason", ""))
    if reason.startswith("JUDGE_ERROR:"):
        logger.error("LLM judge failed: %s", reason)
        return _judge_failure_result(score)

    if verdict not in {"allow", "block"}:
        logger.error("LLM judge returned an invalid verdict: %r", verdict)
        return _judge_failure_result(score)

    if model_stub and _is_judge_stub_active():
        reason = f"{reason} (ML score {score:.2f} is also a stub and is not real yet.)"

    return {
        "verdict": verdict,
        "score": score,
        "reason": reason,
        "layer": "judge",
    }
