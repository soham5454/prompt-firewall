"""ML classifier stub for prompt injection scoring (Ubuntu CPU-only)."""

# TODO(ML): Replace this stub with a real CPU-friendly ML model trained via train.py
# (e.g., TF-IDF + LogisticRegression, or an ONNX-quantized small transformer on CPU).
# TODO(ML): Load the serialized model artifact at module startup and handle errors.

IS_STUB = True
STUB_REASON = (
    "ML classifier is a stub and is not real yet "
    "(TODO(ML): train and load a real CPU model)."
)


def predict_score(text: str) -> float:
    """Return a prompt injection probability score between 0.0 and 1.0.

    Stub owned by ML: returns 0.0 for empty input and 0.5 otherwise so
    non-rule traffic exercises the LLM judge branch until a real model exists.
    """
    if not text or not text.strip():
        return 0.0

    # TODO(ML): Run CPU inference and return P(attack) in [0.0, 1.0].
    return 0.5
