"""FastAPI service exposing the prompt injection & jailbreak firewall."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.pipeline import check

# TODO(Backend): Add API key authentication, rate limiting, and structured audit logging.
# TODO(Backend): Load host/port/CORS settings from .env via python-dotenv.

app = FastAPI(
    title="Prompt Injection & Jailbreak Firewall",
    description="Skeleton firewall service combining regex rules, ML scoring, and an LLM judge.",
    version="0.1.0",
)


class CheckRequest(BaseModel):
    """Payload for POST /check."""

    text: str = Field(..., description="Prompt or user text to evaluate.")


class CheckResponse(BaseModel):
    """Firewall verdict returned by POST /check."""

    verdict: Literal["allow", "block"]
    score: float = Field(..., ge=0.0, le=1.0)
    reason: str


@app.get("/health")
def health() -> dict[str, str]:
    """Simple liveness endpoint."""
    return {"status": "ok"}


@app.post("/check", response_model=CheckResponse)
def check_endpoint(payload: CheckRequest) -> CheckResponse:
    """Evaluate input text through the firewall pipeline."""
    result = check(payload.text)
    return CheckResponse(**result)
