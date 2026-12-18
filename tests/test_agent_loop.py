"""Unit tests for the DeepSeek agent loop in services/llm_service.py.

We don't hit the real DeepSeek API. Instead, monkeypatch `_call_chat` to
simulate the model's behavior:
  - returns final text → loop terminates
  - returns tool_calls   → loop appends tool result, then iterates
  - emits an unknown tool name → loop returns the error dict
  - exceeds MAX_TOOL_CALLS → loop returns the budget-exceeded sentinel
  - exceeds MAX_ITERATIONS → loop returns the iteration-exhausted sentinel
"""

from __future__ import annotations


from services import llm_service


# ── Helpers ────────────────────────────────────────────────────────────────────


class _FakeMsg:
    def __init__(self, content: str = "", tool_calls: list | None = None):
        self.content = content
        self.tool_calls = tool_calls


class _FakeChoice:
    def __init__(self, msg: _FakeMsg):
        self.message = msg


class _FakeResponse:
    def __init__(self, msg: _FakeMsg):
        self.choices = [_FakeChoice(msg)]


class _FakeToolCall:
    def __init__(self, tc_id: str, name: str, arguments: str):
        self.id = tc_id
        self.function = type("_Fn", (), {"name": name, "arguments": arguments})()


def _final(content: str) -> _FakeResponse:
    return _FakeResponse(_FakeMsg(content=content))


def _with_tool_calls(calls: list[_FakeToolCall], content: str = "") -> _FakeResponse:
    return _FakeResponse(_FakeMsg(content=content, tool_calls=calls))


def _scripted_responses(items: list):
    """Return a function that pops an item from `items` per call."""
    items = list(items)  # local copy

    def _next(*_args, **_kwargs):
        return items.pop(0)

    return _next


# ── Test cases ────────────────────────────────────────────────────────────────


def test_agent_loop_terminates_on_plain_text(monkeypatch):
    """No tool_calls → loop returns content immediately."""
    monkeypatch.setattr(llm_service, "_call_chat", lambda *a, **kw: _final("hello world"))
    out, _trace = llm_service._run_agent_loop("sys", "user")
    assert out == "hello world"


def test_agent_loop_handles_tool_call_then_final(monkeypatch):
    """Model emits one tool_call, then a final answer."""
    tc = _FakeToolCall("call_1", "query_user_history", '{"user_id": 7, "limit": 5}')
    responses = [
        _with_tool_calls([tc]),
        _final("done after tool"),
    ]
    monkeypatch.setattr(llm_service, "_call_chat", _scripted_responses(responses))
    # Patch the tool so we don't touch real DB.
    monkeypatch.setitem(
        llm_service.TOOL_REGISTRY,
        "query_user_history",
        lambda user_id, limit=20: {"rows": [{"id": user_id}], "limit": limit},
    )

    out, _trace = llm_service._run_agent_loop("sys", "user", tools=llm_service.TOOL_SPECS)
    assert "done after tool" in out


def test_agent_loop_unknown_tool_returns_error_dict(monkeypatch):
    """If the model calls a tool we don't know, the loop keeps going."""
    tc = _FakeToolCall("call_1", "no_such_tool", "{}")
    responses = [
        _with_tool_calls([tc]),
        _final("ok"),
    ]
    monkeypatch.setattr(llm_service, "_call_chat", _scripted_responses(responses))

    out, _trace = llm_service._run_agent_loop("sys", "user", tools=llm_service.TOOL_SPECS)
    assert out == "ok"


def test_agent_loop_exhausts_max_tool_calls(monkeypatch):
    """If the model keeps requesting tools past the budget, return the sentinel."""
    tc = _FakeToolCall("call_1", "query_user_history", '{"user_id": 1, "limit": 1}')
    # The model never returns a final answer — only tool calls.
    monkeypatch.setattr(llm_service, "_call_chat", lambda *a, **kw: _with_tool_calls([tc]))
    monkeypatch.setitem(
        llm_service.TOOL_REGISTRY,
        "query_user_history",
        lambda user_id, limit=20: {"rows": [], "limit": limit},
    )

    out, _trace = llm_service._run_agent_loop(
        "sys",
        "user",
        tools=llm_service.TOOL_SPECS,
        max_tool_calls=3,
    )
    assert "exceeded tool call budget" in out


def test_agent_loop_exhausts_max_iterations(monkeypatch):
    """If we hit the iteration cap before getting a final answer, return sentinel."""
    tc = _FakeToolCall("call_1", "query_user_history", '{"user_id": 1, "limit": 1}')
    monkeypatch.setattr(llm_service, "_call_chat", lambda *a, **kw: _with_tool_calls([tc]))
    monkeypatch.setitem(
        llm_service.TOOL_REGISTRY,
        "query_user_history",
        lambda user_id, limit=20: {"rows": [], "limit": limit},
    )

    out, _trace = llm_service._run_agent_loop(
        "sys",
        "user",
        tools=llm_service.TOOL_SPECS,
        max_iterations=2,
        max_tool_calls=100,  # high so we hit iteration limit first
    )
    assert "agent loop exhausted" in out


def test_agent_loop_metric_records_outcome_final(monkeypatch):
    """Final answer increments the metric with outcome='final'."""
    from services.metrics import LLM_AGENT_ITERATION_COUNTER

    before = LLM_AGENT_ITERATION_COUNTER.labels(
        agent_role="test_final",
        outcome="final",
    )._value.get()
    monkeypatch.setattr(llm_service, "_call_chat", lambda *a, **kw: _final("ok"))
    llm_service._run_agent_loop("sys", "user", agent_role="test_final")
    after = LLM_AGENT_ITERATION_COUNTER.labels(
        agent_role="test_final",
        outcome="final",
    )._value.get()
    assert after == before + 1


def test_agent_loop_metric_records_outcome_exhausted_iter(monkeypatch):
    """Iteration exhaustion increments metric with outcome='exhausted_iter'."""
    from services.metrics import LLM_AGENT_ITERATION_COUNTER

    tc = _FakeToolCall("call_1", "query_user_history", '{"user_id": 1}')
    monkeypatch.setattr(llm_service, "_call_chat", lambda *a, **kw: _with_tool_calls([tc]))
    monkeypatch.setitem(
        llm_service.TOOL_REGISTRY,
        "query_user_history",
        lambda user_id, limit=20: {"rows": [], "limit": limit},
    )

    before = LLM_AGENT_ITERATION_COUNTER.labels(
        agent_role="test_iter",
        outcome="exhausted_iter",
    )._value.get()
    llm_service._run_agent_loop(
        "sys",
        "user",
        tools=llm_service.TOOL_SPECS,
        max_iterations=1,
        max_tool_calls=100,
        agent_role="test_iter",
    )
    after = LLM_AGENT_ITERATION_COUNTER.labels(
        agent_role="test_iter",
        outcome="exhausted_iter",
    )._value.get()
    assert after == before + 1


def test_tool_call_metric_increments_on_success(monkeypatch):
    """A successful tool call increments LLM_TOOL_CALL_COUNTER."""
    from services.metrics import LLM_TOOL_CALL_COUNTER

    tc = _FakeToolCall("call_1", "query_user_history", '{"user_id": 1}')
    responses = [
        _with_tool_calls([tc]),
        _final("done"),
    ]
    monkeypatch.setattr(llm_service, "_call_chat", _scripted_responses(responses))
    monkeypatch.setitem(
        llm_service.TOOL_REGISTRY,
        "query_user_history",
        lambda user_id, limit=20: {"rows": [], "limit": limit},
    )

    before = LLM_TOOL_CALL_COUNTER.labels(
        tool_name="query_user_history",
        agent_role="test_metric",
    )._value.get()
    llm_service._run_agent_loop(
        "sys",
        "user",
        tools=llm_service.TOOL_SPECS,
        agent_role="test_metric",
    )
    after = LLM_TOOL_CALL_COUNTER.labels(
        tool_name="query_user_history",
        agent_role="test_metric",
    )._value.get()
    assert after == before + 1


def test_all_tool_specs_have_required_fields():
    """Every tool spec must have type=function and a name."""
    for spec in llm_service.TOOL_SPECS:
        assert spec["type"] == "function"
        assert "name" in spec["function"]
        assert "description" in spec["function"]
        assert "parameters" in spec["function"]
        params = spec["function"]["parameters"]
        assert params.get("type") == "object"
        assert isinstance(params.get("properties"), dict)
        assert isinstance(params.get("required"), list)
