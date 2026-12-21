"""Firewall orchestration pipeline: rules -> ML score -> LLM judge."""

import logging
import os
from typing import Any
import unicodedata

from app import judge as judge_module
from app import model as model_module
from app.judge import judge
from app.model import predict_score, vocabulary_coverage
from app.normalize import normalize
from app.rules import check_rules

LOW_RISK_THRESHOLD = 0.3
HIGH_RISK_THRESHOLD = 0.8
DEFAULT_ROUTING = "band"
VALID_ROUTING_MODES = ("band", "wide", "judge_all", "lang_aware")
WIDE_ALLOW_THRESHOLD = 0.05
WIDE_BLOCK_THRESHOLD = 0.85
NON_LATIN_LETTER_SHARE_THRESHOLD = 0.20
VOCAB_COVERAGE_THRESHOLD = 0.50
JUDGE_FAILURE_REASON = "Judge unavailable, blocked for safety."
logger = logging.getLogger(__name__)

# Unicode codepoint ranges belonging to the Latin script (used by lang_aware routing).
LATIN_SCRIPT_RANGES: tuple[tuple[int, int], ...] = (
    (0x0041, 0x005A),   # Basic Latin uppercase
    (0x0061, 0x007A),   # Basic Latin lowercase
    (0x00AA, 0x00AA),   # Feminine ordinal indicator
    (0x00BA, 0x00BA),   # Masculine ordinal indicator
    (0x00C0, 0x00D6),   # Latin-1 Supplement letters
    (0x00D8, 0x00F6),
    (0x00F8, 0x00FF),
    (0x0100, 0x017F),   # Latin Extended-A
    (0x0180, 0x024F),   # Latin Extended-B
    (0x0250, 0x02AF),   # IPA Extensions
    (0x02B0, 0x02B8),   # Spacing Modifier Latin letters
    (0x02E0, 0x02E4),   # Modifier small Latin letters
    (0x1D00, 0x1D25),   # Phonetic Extensions
    (0x1D2C, 0x1D5C),
    (0x1D62, 0x1D65),
    (0x1D6B, 0x1D77),
    (0x1D79, 0x1DBE),
    (0x1E00, 0x1EFF),   # Latin Extended Additional
    (0x2071, 0x2071),   # Superscript i
    (0x207F, 0x207F),   # Superscript n
    (0x2090, 0x209C),   # Subscript Latin letters
    (0x212A, 0x212B),   # Kelvin / Angstrom signs
    (0x2132, 0x2132),   # Turned capital F
    (0x214E, 0x214E),   # Turned small f
    (0x2183, 0x2184),   # Roman numeral / Latin reversed C
    (0x2C60, 0x2C7F),   # Latin Extended-C
    (0xA720, 0xA7FF),   # Latin Extended-D
    (0xAB30, 0xAB6F),   # Latin Extended-E
    (0xFB00, 0xFB06),   # Latin ligatures
    (0xFF21, 0xFF3A),   # Fullwidth Latin uppercase
    (0xFF41, 0xFF5A),   # Fullwidth Latin lowercase
    (0x10780, 0x107BF), # Latin Extended-F
    (0x1DF00, 0x1DFFF), # Latin Extended-G
)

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
    """Return active ROUTING mode: 'band' (default), 'wide', 'judge_all', or 'lang_aware'."""
    mode = os.getenv("ROUTING", DEFAULT_ROUTING).strip().lower() or DEFAULT_ROUTING
    if mode not in VALID_ROUTING_MODES:
        raise ValueError(
            f"Invalid ROUTING={mode!r}; expected one of {', '.join(VALID_ROUTING_MODES)}."
        )
    return mode


def _is_latin_letter(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in LATIN_SCRIPT_RANGES)


def non_latin_letter_share(text: str) -> float:
    """Return the fraction of Unicode letters in text outside Latin script ranges."""
    total_letters = 0
    non_latin = 0
    for ch in text:
        if unicodedata.category(ch).startswith("L"):
            total_letters += 1
            if not _is_latin_letter(ch):
                non_latin += 1
    if total_letters == 0:
        return 0.0
    return non_latin / total_letters


def _safe_vocab_coverage(text: str) -> float:
    """Compute classifier vocabulary coverage, returning 0.0 if model artifact is absent."""
    try:
        return float(vocabulary_coverage(text))
    except FileNotFoundError:
        return 0.0


def _should_escalate_lang_aware(orig_text: str, active_text: str) -> bool:
    """Return True when non-Latin script share is high or classifier vocab coverage is low."""
    if max(non_latin_letter_share(orig_text), non_latin_letter_share(active_text)) > NON_LATIN_LETTER_SHARE_THRESHOLD:
        return True
    return _safe_vocab_coverage(active_text) < VOCAB_COVERAGE_THRESHOLD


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
           - 'lang_aware': 'band' thresholds, plus escalate if non-Latin share > 0.20 or vocab coverage < 0.50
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
    active_text = norm_text if (has_normalized_variant and norm_score >= orig_score) else text
    model_stub = _is_model_stub_active()

    if routing_mode != "judge_all":
        if routing_mode == "wide":
            allow_threshold, block_threshold = WIDE_ALLOW_THRESHOLD, WIDE_BLOCK_THRESHOLD
        else:
            allow_threshold, block_threshold = get_thresholds()

        escalate_ood = (
            routing_mode == "lang_aware"
            and _should_escalate_lang_aware(text, active_text)
        )

        if not escalate_ood and score < allow_threshold:
            reason = f"Allowed by ML classifier (score {score:.2f} < {allow_threshold:.2f})."
            if model_stub:
                reason = f"{reason} Note: {model_module.STUB_REASON}"
            return {
                "verdict": "allow",
                "score": score,
                "reason": reason,
                "layer": "classifier",
            }

        if not escalate_ood and score > block_threshold:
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

    judge_input = active_text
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
