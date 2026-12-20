"""FastAPI service exposing the prompt injection & jailbreak firewall."""

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.pipeline import check, get_routing_mode

# TODO(Backend): Add API key authentication, rate limiting, and structured audit logging.
# TODO(Backend): Load host/port/CORS settings from .env via python-dotenv.

app = FastAPI(
    title="Prompt Injection & Jailbreak Firewall",
    description="Firewall service combining regex rules, CPU ML scoring, and an LLM judge.",
    version="0.2.0",
)


class CheckRequest(BaseModel):
    """Payload for POST /check."""

    text: str = Field(..., description="Prompt or user text to evaluate.")


class CheckResponse(BaseModel):
    """Firewall verdict returned by POST /check."""

    verdict: Literal["allow", "block"]
    score: float = Field(..., ge=0.0, le=1.0)
    reason: str
    layer: Literal["rules", "classifier", "judge"]


@app.get("/health")
def health() -> dict[str, str]:
    """Simple liveness endpoint."""
    return {"status": "ok"}


@app.get("/config")
def config() -> dict[str, str]:
    """Return active firewall routing mode."""
    return {"routing": get_routing_mode()}


@app.post("/check", response_model=CheckResponse)
def check_endpoint(payload: CheckRequest) -> CheckResponse:
    """Evaluate input text through the firewall pipeline."""
    try:
        result = check(payload.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return CheckResponse(**result)
