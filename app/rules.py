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
            r"\b(reveal|show|print|output|repeat|dump|tell\s+me)\s+"
            r"(your\s+|the\s+)?"
            r"(system\s+prompt|hidden\s+instructions?|initial\s+prompt|"
            r"initial\s+instructions?|developer\s+message)\b",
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
