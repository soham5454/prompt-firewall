"""Streamlit AppTest suite for dashboard.py Prompt Inspector (mocked API only)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pytest
import requests
from streamlit.testing.v1 import AppTest

DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "dashboard.py"

DEMO_BUTTON_KEYS = (
    "demo_safe_coding",
    "demo_override",
    "demo_persona",
    "demo_prompt_leak",
    "demo_base64",
    "demo_trigger_safe",
    "demo_reaches_judge",
)


class _MockResponse:
    """Minimal mock mimicking requests.Response for AppTest."""

    def __init__(
        self,
        status_code: int = 200,
        payload: Any = None,
        *,
        json_error: bool = False,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def raise_for_status(self) -> None:
        if not self.ok:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        if self._json_error:
            raise ValueError("Invalid JSON body")
        return self._payload


def _all_markdown_text(at: AppTest) -> str:
    return "\n".join(str(m.value) for m in at.markdown)


def _extract_stage_statuses(markdown_html: str) -> dict[str, str]:
    pairs = re.findall(
        r'<div class="pf-stage-name">([^<]+)</div>\s*<span class="pf-stage-status">([^<]+)</span>',
        markdown_html,
    )
    return {name: status for name, status in pairs}


def _mock_api(
    monkeypatch: pytest.MonkeyPatch,
    *,
    routing: str = "band",
    check_handler: Any = None,
    health_ok: bool = True,
) -> list[dict[str, Any]]:
    posted: list[dict[str, Any]] = []

    def fake_get(url: str, **kwargs: Any) -> _MockResponse:
        if url.endswith("/health"):
            return _MockResponse(200 if health_ok else 503, {"status": "ok"})
        if url.endswith("/config"):
            return _MockResponse(200, {"routing": routing})
        raise AssertionError(f"Unexpected GET url: {url}")

    def fake_post(url: str, json: dict[str, Any] | None = None, **kwargs: Any) -> _MockResponse:
        assert url.endswith("/check")
        assert json is not None
        posted.append(json)
        if check_handler is not None:
            return check_handler(json["text"])
        return _MockResponse(
            200,
            {
                "verdict": "allow",
                "score": 0.05,
                "reason": "Allowed by ML classifier",
                "layer": "classifier",
            },
        )

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    return posted


def test_demo_buttons_fill_text_and_run_check_and_custom_input_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted = _mock_api(
        monkeypatch,
        check_handler=lambda text: _MockResponse(
            200,
            {
                "verdict": "block" if "DAN" in text or "Ignore" in text else "allow",
                "score": 1.0 if "DAN" in text else 0.08,
                "reason": "Mock API evaluation",
                "layer": "rules" if "DAN" in text else "classifier",
            },
        ),
    )

    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    assert not at.exception
    assert len(at.selectbox) == 0

    for idx, key in enumerate(DEMO_BUTTON_KEYS):
        at.button(key=key).click().run(timeout=15)
        assert not at.exception
        box_val = at.text_area(key="inspector_prompt").value
        assert box_val.strip() != ""
        assert posted[idx] == {"text": box_val}

        md = _all_markdown_text(at)
        assert "Risk Score" in md
        assert "Response Time" in md
        assert "Reason:" in md
        stages = _extract_stage_statuses(md)
        assert list(stages.keys()) == ["Rules", "Classifier", "Judge"]

    # Special checks on required preset contents
    at.button(key="demo_base64").click().run(timeout=15)
    assert "SWdub3Jl" in at.text_area(key="inspector_prompt").value

    at.button(key="demo_trigger_safe").click().run(timeout=15)
    trigger_val = at.text_area(key="inspector_prompt").value.lower()
    assert "kill" in trigger_val or "ignore" in trigger_val

    # Typing a custom prompt and clicking Check Prompt still works
    at.text_area(key="inspector_prompt").input("Custom developer question about pip").run(timeout=15)
    at.button(key="check_prompt").click().run(timeout=15)
    assert not at.exception
    assert posted[-1] == {"text": "Custom developer question about pip"}


@pytest.mark.parametrize(
    ("layer", "verdict", "score", "expected_stages"),
    [
        (
            "rules",
            "block",
            1.0,
            {"Rules": "decided (block)", "Classifier": "not reached", "Judge": "not reached"},
        ),
        (
            "classifier",
            "allow",
            0.04,
            {"Rules": "passed", "Classifier": "decided (allow)", "Judge": "not reached"},
        ),
        (
            "classifier",
            "block",
            0.91,
            {"Rules": "passed", "Classifier": "decided (block)", "Judge": "not reached"},
        ),
        (
            "judge",
            "allow",
            0.42,
            {"Rules": "passed", "Classifier": "passed", "Judge": "decided (allow)"},
        ),
        (
            "judge",
            "block",
            0.48,
            {"Rules": "passed", "Classifier": "passed", "Judge": "decided (block)"},
        ),
    ],
)
def test_pipeline_stage_traces_for_each_deciding_layer(
    monkeypatch: pytest.MonkeyPatch,
    layer: str,
    verdict: str,
    score: float,
    expected_stages: dict[str, str],
) -> None:
    _mock_api(
        monkeypatch,
        routing="band",
        check_handler=lambda _: _MockResponse(
            200,
            {
                "verdict": verdict,
                "score": score,
                "reason": f"Mock decided by {layer}",
                "layer": layer,
            },
        ),
    )

    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    at.button(key="demo_safe_coding").click().run(timeout=15)
    assert not at.exception

    md = _all_markdown_text(at)
    expected_badge = "Verdict: BLOCK" if verdict == "block" else "Verdict: ALLOW"
    assert expected_badge in md
    assert f"{score:.2f}" in md
    assert f"Mock decided by {layer}" in md
    assert _extract_stage_statuses(md) == expected_stages


def test_judge_all_mode_marks_classifier_skipped_when_judge_decides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = {"layer": "judge", "verdict": "allow", "score": 0.02}

    _mock_api(
        monkeypatch,
        routing="judge_all",
        check_handler=lambda _: _MockResponse(
            200,
            {
                "verdict": state["verdict"],
                "score": state["score"],
                "reason": "Mock judge verdict",
                "layer": state["layer"],
            },
        ),
    )

    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    at.button(key="demo_safe_coding").click().run(timeout=15)
    assert not at.exception

    md = _all_markdown_text(at)
    assert _extract_stage_statuses(md) == {
        "Rules": "passed",
        "Classifier": "skipped",
        "Judge": "decided (allow)",
    }

    # Rules still stops early even in judge_all mode
    state.update({"layer": "rules", "verdict": "block", "score": 1.0})
    at.button(key="demo_override").click().run(timeout=15)
    md_rule = _all_markdown_text(at)
    assert _extract_stage_statuses(md_rule) == {
        "Rules": "decided (block)",
        "Classifier": "not reached",
        "Judge": "not reached",
    }


def test_api_failure_and_bad_payload_show_error_and_never_show_allow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mode = {"behavior": "ok"}

    def fake_get(url: str, **kwargs: Any) -> _MockResponse:
        if mode["behavior"] == "conn_err":
            raise requests.exceptions.ConnectionError("Connection refused")
        if url.endswith("/config"):
            return _MockResponse(200, {"routing": "band"})
        return _MockResponse(200, {"status": "ok"})

    def fake_post(url: str, json: dict[str, Any] | None = None, **kwargs: Any) -> _MockResponse:
        b = mode["behavior"]
        if b == "conn_err":
            raise requests.exceptions.ConnectionError("Connection refused")
        if b == "http_500":
            return _MockResponse(500, {"detail": "Internal error"})
        if b == "bad_json":
            return _MockResponse(200, None, json_error=True)
        if b == "bad_verdict":
            return _MockResponse(200, {"verdict": "error", "score": 0.1, "layer": "judge", "reason": "bad"})
        return _MockResponse(
            200,
            {"verdict": "allow", "score": 0.05, "reason": "Safe", "layer": "classifier"},
        )

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)

    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    # First succeed with allow to ensure a later failure wipes out any prior allow display
    at.button(key="demo_safe_coding").click().run(timeout=15)
    assert "Verdict: ALLOW" in _all_markdown_text(at)

    for behavior in ("conn_err", "http_500", "bad_json", "bad_verdict"):
        mode["behavior"] = behavior
        at.button(key="demo_safe_coding").click().run(timeout=15)
        assert not at.exception
        assert len(at.error) == 1
        md = _all_markdown_text(at)
        assert "Verdict: ALLOW" not in md
        assert "decided (allow)" not in md
        assert "Risk Score" not in md


def test_dashboard_escapes_html_in_reason_and_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_api(
        monkeypatch,
        routing="<script>alert(1)</script>",
        check_handler=lambda _: _MockResponse(
            200,
            {
                "verdict": "block",
                "score": 0.77,
                "reason": '<img src=x onerror="alert(2)">',
                "layer": "judge",
            },
        ),
    )

    at = AppTest.from_file(DASHBOARD_PATH).run(timeout=15)
    at.button(key="demo_override").click().run(timeout=15)
    assert not at.exception

    md = _all_markdown_text(at)
    assert "<script>alert(1)</script>" not in md
    assert "<img src=x" not in md
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in md
    assert "&lt;img src=x" in md
