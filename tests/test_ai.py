import datetime
import json
from unittest.mock import MagicMock

import pytest
import requests

from study_coach import ai


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)


@pytest.fixture
def no_secrets(monkeypatch):
    monkeypatch.setattr(ai, "_secret", lambda name: "")


def _ok_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    return resp


def test_missing_key_raises(monkeypatch, no_secrets):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ai.GroqError, match="GROQ_API_KEY not found"):
        ai.chat("hi")


def test_timeout_raises(monkeypatch, api_key):
    def fake_post(*args, **kwargs):
        raise requests.exceptions.Timeout()

    monkeypatch.setattr(ai.requests, "post", fake_post)
    with pytest.raises(ai.GroqError, match="timed out"):
        ai.chat("hi")


def test_http_error_raises(monkeypatch, api_key):
    resp = MagicMock()
    resp.status_code = 429
    resp.text = "rate limited"
    resp.raise_for_status.side_effect = requests.exceptions.HTTPError(response=resp)
    monkeypatch.setattr(ai.requests, "post", lambda *a, **k: resp)
    with pytest.raises(ai.GroqError, match="429"):
        ai.chat("hi")


def test_unexpected_error_raises(monkeypatch, api_key):
    resp = _ok_response("x")
    resp.json.return_value = {}  # malformed body -> KeyError
    monkeypatch.setattr(ai.requests, "post", lambda *a, **k: resp)
    with pytest.raises(ai.GroqError):
        ai.chat("hi")


def test_chat_success_uses_env_model_and_timeout(monkeypatch, api_key):
    monkeypatch.setenv("GROQ_MODEL", "custom/model")
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update(url=url, headers=headers, json=json, timeout=timeout)
        return _ok_response("  plan text  ")

    monkeypatch.setattr(ai.requests, "post", fake_post)
    assert ai.chat("prompt", system="sys") == "plan text"
    assert captured["url"] == ai.GROQ_URL
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["json"]["model"] == "custom/model"
    assert captured["json"]["messages"][0] == {"role": "system", "content": "sys"}
    assert captured["json"]["messages"][1] == {"role": "user", "content": "prompt"}
    assert captured["timeout"] == ai.REQUEST_TIMEOUT


def test_default_model(monkeypatch, no_secrets):
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert ai.resolve_model() == "openai/gpt-oss-120b"


def test_generate_study_plan_prompt_contains_inputs(monkeypatch, api_key):
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured["prompt"] = json["messages"][1]["content"]
        return _ok_response("ok")

    monkeypatch.setattr(ai.requests, "post", fake_post)
    ai.generate_study_plan(
        ["Math", "DSA"],
        3.0,
        {"Math": 5, "DSA": 2},
        datetime.time(9, 0),
        datetime.time(12, 0),
    )
    assert "Math (priority 5/5)" in captured["prompt"]
    assert "DSA (priority 2/5)" in captured["prompt"]
    assert "09:00 AM to 12:00 PM (3.0 hours total)" in captured["prompt"]
    assert "The first block starts at 09:00, the last block ends at 12:00" in captured["prompt"]


VALID_PLAN = json.dumps(
    {
        "blocks": [
            {"start": "09:00", "end": "09:45", "kind": "study", "subject": "Math"},
            {"start": "09:45", "end": "09:50", "kind": "break", "subject": ""},
            {"start": "09:50", "end": "10:00", "kind": "review", "subject": "Math"},
        ],
        "motivation": "You can do it.",
    }
)


def _plan(**kwargs):
    return ai.generate_study_plan(
        ["Math"], 1.0, {"Math": 3}, datetime.time(9, 0), datetime.time(10, 0), **kwargs
    )


def _scripted_post(monkeypatch, replies):
    """Make requests.post return each reply in turn; record every request payload."""
    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append(json)
        reply = replies[len(calls) - 1]
        if isinstance(reply, Exception):
            raise reply
        return _ok_response(reply)

    monkeypatch.setattr(ai.requests, "post", fake_post)
    return calls


def test_plan_valid_json_first_try(monkeypatch, api_key):
    calls = _scripted_post(monkeypatch, [VALID_PLAN])
    result = _plan()
    assert result.source == "groq"
    assert [b.kind for b in result.schedule.blocks] == ["study", "break", "review"]
    assert result.schedule.motivation == "You can do it."
    assert len(calls) == 1
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_plan_retries_with_validation_error(monkeypatch, api_key):
    bad = json.dumps(
        {"blocks": [{"start": "09:00", "end": "09:30", "kind": "study", "subject": "Math"}]}
    )
    calls = _scripted_post(monkeypatch, [bad, VALID_PLAN])
    result = _plan()
    assert result.source == "groq"
    assert len(calls) == 2
    retry_prompt = calls[1]["messages"][1]["content"]
    assert "rejected because blocks cover 30 minutes but the window is 60" in retry_prompt


def test_plan_falls_back_after_repeated_invalid_output(monkeypatch, api_key):
    calls = _scripted_post(monkeypatch, ["not json", "still not json"])
    result = _plan()
    assert len(calls) == ai.PLAN_ATTEMPTS
    assert result.source == "fallback"
    assert "invalid schedule" in result.note
    assert result.schedule.blocks[0].start == "09:00"
    assert result.schedule.blocks[-1].end == "10:00"


def test_plan_falls_back_on_api_errors(monkeypatch, api_key):
    timeout = requests.exceptions.Timeout()
    _scripted_post(monkeypatch, [timeout, timeout])
    result = _plan()
    assert result.source == "fallback"
    assert "timed out" in result.note


def test_plan_without_key_raises(monkeypatch, no_secrets):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ai.GroqError, match="GROQ_API_KEY not found"):
        _plan()


def test_chat_without_json_mode_sends_no_response_format(monkeypatch, api_key):
    calls = _scripted_post(monkeypatch, ["hello"])
    ai.chat("hi")
    assert "response_format" not in calls[0]


def test_feedback_prompt_includes_average(monkeypatch, api_key):
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured["prompt"] = json["messages"][1]["content"]
        return _ok_response("ok")

    monkeypatch.setattr(ai.requests, "post", fake_post)
    ai.get_ai_feedback("some plan", [6, 8])
    assert "average recent focus score is 7.0/10" in captured["prompt"]
