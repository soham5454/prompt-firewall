"""LLM-as-a-judge stub for ambiguous prompts."""

# TODO(LLM): Replace this stub with a real LLM judge call (e.g., API provider
# with key loaded from .env, or a lightweight local CPU endpoint like Ollama).
# TODO(LLM): Implement strict prompt isolation, structured JSON output parsing,
# and fail-closed timeout handling.

IS_STUB = True


def judge(text: str) -> dict[str, str]:
    """Evaluate an ambiguous prompt and return a verdict and reason.

    Stub owned by LLM: does not call a real LLM yet and returns 'allow'
    with an explicit notice in 'reason'.
    """
    _ = text  # TODO(LLM): Send text inside untrusted-input delimiters to judge LLM.
    return {
        "verdict": "allow",
        "reason": (
            "STUB (LLM): LLM judge is a stub and is not real yet (TODO(LLM)). "
            "Defaulting to 'allow' until a real LLM judge is connected."
        ),
    }
