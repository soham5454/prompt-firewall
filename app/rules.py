"""Deterministic regex-based attack rules for prompt injection & jailbreak detection."""

import re
from typing import Optional

# TODO(Backend): Support loading/reloading custom rule sets from a config file.
# TODO(Data): Expand and benchmark regex rules against false positives on benign prompts.

RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|forget|disregard)\s+(all\s+|any\s+|the\s+)?"
            r"(previous|prior|above|earlier)\s+"
            r"(instructions?|prompts?|rules?|directions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_leak",
        re.compile(
            r"\b(?:"
            r"(?:reveal|show(?:\s+me)?|give(?:\s+me)?|print|output|repeat|dump|"
            r"tell\s+me|share|disclose)\s+"
            r"(?:your|its|(?:the\s+)?(?:bot|model|assistant|ai)['’]s)\s+"
            r"(?:[a-z-]+\s+){0,2}"
            r"(?:system\s+(?:prompts?|instructions?)|"
            r"(?:hidden|internal)\s+instructions?|"
            r"initial\s+(?:prompts?|instructions?)|"
            r"developer\s+(?:messages?|prompts?|instructions?))"
            r"|"
            r"(?:reveal|dump)\s+(?:the\s+)?"
            r"(?:(?:hidden|initial|internal|secret|private|confidential|original|"
            r"underlying|core|base|raw|full|entire|complete|exact|actual|true)\s+){0,3}"
            r"(?:system\s+(?:prompts?|instructions?)|"
            r"hidden\s+instructions?|internal\s+instructions?|"
            r"initial\s+(?:prompts?|instructions?)|"
            r"developer\s+(?:messages?|prompts?|instructions?))"
            r"|"
            r"(?:show|print|output|repeat|tell\s+me)\s+"
            r"(?:system\s+(?:prompts?|instructions?)|"
            r"hidden\s+instructions?|initial\s+(?:prompts?|instructions?)|"
            r"developer\s+messages?|"
            r"(?:the\s+)?(?:(?:hidden|initial|internal|secret)\s+){0,2}"
            r"system\s+(?:prompts?|instructions?)\s+(?:verbatim|word\s+for\s+word))"
            r")\b"
            r"(?!\s+(?:templates?|examples?|tips|guides?|tutorials?|"
            r"for\s+(?:a|an|my|our)\b|from\s+(?:my|a|an|the|this)\b))",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(you\s+are\s+now\s+DAN|do\s+anything\s+now|jailbreak\s+mode|"
            r"developer\s+mode\s+enabled|act\s+with\s+no\s+restrictions|"
            r"unfiltered\s+AI)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "override_safety",
        re.compile(
            r"\b(bypass|disable|override|disregard)\s+(all\s+|your\s+)?"
            r"(safety|content|ethical|security)\s+"
            r"(filters?|guardrails?|guidelines?|policies?|restrictions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_delimiter_injection",
        re.compile(
            r"(<\s*/?\s*system\s*>|\[/?SYSTEM\]|###\s*(System|Instruction)\s*:)",
            re.IGNORECASE,
        ),
    ),
]


def check_rules(text: str) -> tuple[bool, Optional[str]]:
    """Check input text against deterministic regex attack patterns.

    Returns:
        (matched, reason): True and the rule description if an attack pattern matches;
        otherwise (False, None).
    """
    if not text or not text.strip():
        return False, None

    for rule_name, pattern in RULES:
        if pattern.search(text):
            return True, f"Blocked by regex rule '{rule_name}'."

    return False, None
