"""tests/test_llm_metrics.py — Tests for LLM usage metrics (tokens, cost).

Verify the wire-up of:
- _model_cost_usd: pricing math matches DeepSeek published rates
- _call_chat: passes token counts to LLM_TOKEN_COUNTER / LLM_COST_USD
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from services.llm_service import _call_chat, _model_cost_usd
from services.metrics import LLM_TOKEN_COUNTER, LLM_REQUEST_COUNTER, LLM_COST_USD


# ── _model_cost_usd (pricing math) ────────────────────────────────────────────


def test_cost_deepseek_v3():
    """V3: $0.14/M input, $0.28/M output. 1M input + 1M output = $0.42."""
    cost = _model_cost_usd("deepseek-chat", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert abs(cost - 0.42) < 1e-6


def test_cost_deepseek_r1():
    """R1: $0.55/M input, $2.19/M output. 100k + 50k = $0.055 + $0.1095 = $0.1645."""
    cost = _model_cost_usd("deepseek-reasoner", prompt_tokens=100_000, completion_tokens=50_000)
    assert abs(cost - 0.1645) < 1e-6


def test_cost_zero_tokens():
    """Zero tokens → zero cost."""
    assert _model_cost_usd("deepseek-chat", 0, 0) == 0.0


def test_cost_unknown_model_is_free():
    """Unknown model (no rate) → free. This prevents wild cost estimates."""
    assert _model_cost_usd("gpt-9000", 1_000_000, 1_000_000) == 0.0


# ── _call_chat wires usage to metrics ─────────────────────────────────────────


def _make_response(prompt_tokens: int, completion_tokens: int, model: str = "deepseek-chat"):
    """Build a fake OpenAI ChatCompletion response with usage."""
    response = MagicMock()
    response.usage = MagicMock(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    # choices[0].message must exist because caller inspects it
    response.choices = [MagicMock(message=MagicMock(tool_calls=None, content="ok"))]
    return response


def test_call_chat_records_tokens_and_cost(monkeypatch):
    """A successful call should increment token + cost counters exactly once."""
    fake_response = _make_response(prompt_tokens=1000, completion_tokens=500)

    # Read counter values BEFORE
    before_prompt = LLM_TOKEN_COUNTER.labels(model="deepseek-chat", kind="prompt")._value.get()
    before_completion = LLM_TOKEN_COUNTER.labels(
        model="deepseek-chat", kind="completion"
    )._value.get()
    before_cost = LLM_COST_USD.labels(model="deepseek-chat")._value.get()

    with patch("services.llm_service._get_client") as mock_client:
        mock_client.return_value.chat.completions.create.return_value = fake_response
        _call_chat("deepseek-chat", [{"role": "user", "content": "hi"}])

    # All three counters should have moved by the expected amounts
    after_prompt = LLM_TOKEN_COUNTER.labels(model="deepseek-chat", kind="prompt")._value.get()
    after_completion = LLM_TOKEN_COUNTER.labels(
        model="deepseek-chat", kind="completion"
    )._value.get()
    after_cost = LLM_COST_USD.labels(model="deepseek-chat")._value.get()

    assert after_prompt - before_prompt == 1000
    assert after_completion - before_completion == 500
    # Expected cost: 1000 * 0.14/1e6 + 500 * 0.28/1e6 = 0.00014 + 0.00014 = 0.00028
    assert abs((after_cost - before_cost) - 0.00028) < 1e-9


def test_call_chat_records_success_request(monkeypatch):
    """A successful call increments llm_requests_total{status=success}."""
    fake_response = _make_response(100, 50)

    before = LLM_REQUEST_COUNTER.labels(model="deepseek-chat", status="success")._value.get()
    with patch("services.llm_service._get_client") as mock_client:
        mock_client.return_value.chat.completions.create.return_value = fake_response
        _call_chat("deepseek-chat", [{"role": "user", "content": "hi"}])
    after = LLM_REQUEST_COUNTER.labels(model="deepseek-chat", status="success")._value.get()
    assert after - before == 1


def test_call_chat_records_error_request():
    """A failed call increments llm_requests_total{status=error} and re-raises."""
    before = LLM_REQUEST_COUNTER.labels(model="deepseek-chat", status="error")._value.get()

    with patch("services.llm_service._get_client") as mock_client:
        mock_client.return_value.chat.completions.create.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError):
            _call_chat("deepseek-chat", [{"role": "user", "content": "hi"}])

    after = LLM_REQUEST_COUNTER.labels(model="deepseek-chat", status="error")._value.get()
    assert after - before == 1


def test_call_chat_handles_missing_usage():
    """If response.usage is None (some providers omit it), no error is raised."""
    response = MagicMock()
    response.usage = None
    response.choices = [MagicMock(message=MagicMock(tool_calls=None, content="ok"))]

    with patch("services.llm_service._get_client") as mock_client:
        mock_client.return_value.chat.completions.create.return_value = response
        # Should not raise
        _call_chat("deepseek-chat", [{"role": "user", "content": "hi"}])


# ── _call_chat persists to ai_request_logs (Task #47) ─────────────────────────


def test_call_chat_persists_success_log(monkeypatch):
    """Success call → insert_llm_request_log called with status='success'."""
    fake = _make_response(prompt_tokens=100, completion_tokens=50)
    captured: dict = {}

    def fake_insert(**kwargs):
        captured.update(kwargs)
        return 1

    monkeypatch.setattr("services.llm_service.db_service.insert_llm_request_log", fake_insert)

    with patch("services.llm_service._get_client") as mc:
        mc.return_value.chat.completions.create.return_value = fake
        _call_chat(
            "deepseek-chat",
            [{"role": "user", "content": "hi"}],
            caller="analyst",
            log_current_id=42,
        )

    assert captured["model"] == "deepseek-chat"
    assert captured["status"] == "success"
    assert captured["prompt_tokens"] == 100
    assert captured["completion_tokens"] == 50
    assert captured["caller"] == "analyst"
    assert captured["log_current_id"] == 42
    assert captured["duration_ms"] >= 0
    assert abs(captured["cost_usd"] - _model_cost_usd("deepseek-chat", 100, 50)) < 1e-9
    assert captured["error_message"] is None


def test_call_chat_persists_error_log(monkeypatch):
    """Error path → insert called with status='error' and message; original
    exception still re-raised so the LLM call site can react."""
    captured: dict = {}

    def fake_insert(**kwargs):
        captured.update(kwargs)
        return 1

    monkeypatch.setattr("services.llm_service.db_service.insert_llm_request_log", fake_insert)

    with patch("services.llm_service._get_client") as mc:
        mc.return_value.chat.completions.create.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError):
            _call_chat(
                "deepseek-reasoner",
                [{"role": "user", "content": "hi"}],
                caller="synthesis",
                log_current_id=99,
            )

    assert captured["status"] == "error"
    assert captured["caller"] == "synthesis"
    assert captured["log_current_id"] == 99
    assert captured["error_message"] and "boom" in captured["error_message"]
    assert captured["prompt_tokens"] == 0
    assert captured["completion_tokens"] == 0


def test_call_chat_db_failure_is_silent(monkeypatch):
    """If insert_llm_request_log raises (e.g. Postgres down), _call_chat must
    still return the response object — the LLM call must not fail because
    the DB write blew up."""
    fake = _make_response(prompt_tokens=10, completion_tokens=5)

    def boom(**kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr("services.llm_service.db_service.insert_llm_request_log", boom)

    with patch("services.llm_service._get_client") as mc:
        mc.return_value.chat.completions.create.return_value = fake
        # Should not raise even though the DB write blew up
        resp = _call_chat("deepseek-chat", [{"role": "user", "content": "hi"}], caller="analyst")

    assert resp is fake
