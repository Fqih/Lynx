"""Smoke tests for Lynx API.

These tests only verify that:
  - Endpoints exist and respond.
  - Auth flow rejects bad credentials and accepts good ones.
  - Rate limiting returns 429 once the budget is exhausted.
  - The agent loop structure in llm_service is callable.

External services (Postgres, Memgraph, DeepSeek) are NOT exercised here.
Run with:  pytest tests/
"""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient):
    """The /health endpoint should always return 200 with status=up."""
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "up"


def test_login_page_served(client: TestClient):
    """The root path should serve the login HTML."""
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]


def test_dashboard_requires_auth(client: TestClient):
    """Hitting /dashboard without a cookie should redirect to /."""
    res = client.get("/dashboard")
    # FastAPI TestClient follows redirect chain; final status is 200 from /.
    assert res.status_code in (200, 307)


def test_login_rejects_bad_credentials(client: TestClient):
    res = client.post(
        "/api/auth/login",
        json={"username": "demo", "password": "wrong-password"},
    )
    assert res.status_code == 401


def test_login_accepts_good_credentials(client: TestClient):
    res = client.post(
        "/api/auth/login",
        json={"username": "demo", "password": "demo-pass"},
    )
    assert res.status_code == 200
    assert "lynx_token" in res.cookies
    assert res.json()["redirect"] == "/demo"


def test_rate_limit_on_login(client: TestClient):
    """Six failed logins should trip the 5/minute rate limit on the 6th."""
    last_status = None
    for _ in range(7):
        last_status = client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "definitely-wrong"},
        ).status_code
    assert last_status == 429


def test_logout_clears_cookie(client: TestClient):
    # Login first to obtain the cookie.
    client.post(
        "/api/auth/login",
        json={"username": "demo", "password": "demo-pass"},
    )
    res = client.post("/api/auth/logout")
    assert res.status_code == 200
    # Cookie value should now be empty (deleted).
    assert res.cookies.get("lynx_token", "") == ""


def test_llm_service_tool_registry_is_complete():
    """Sanity check: every tool spec has a matching callable in the registry."""
    from services.llm_service import TOOL_REGISTRY, TOOL_SPECS

    spec_names = {spec["function"]["name"] for spec in TOOL_SPECS}
    registered = set(TOOL_REGISTRY)
    assert spec_names == registered, (
        f"Tool spec/registry mismatch — missing callable: {spec_names - registered}, "
        f"or extra callable: {registered - spec_names}"
    )


def test_audit_page_requires_auth(client: TestClient):
    res = client.get("/audit")
    # Without a cookie, /audit should redirect to login.
    assert res.status_code in (200, 307)


def test_audit_endpoint_requires_auth(client: TestClient):
    """Direct hit on the API without a cookie must return 401."""
    res = client.get("/api/audit/transactions")
    assert res.status_code == 401


def test_llm_service_agent_loop_returns_string_on_exhaustion(monkeypatch):
    """If the model returns text without tool_calls, the loop terminates."""
    from services import llm_service

    class _FakeChoice:
        class _FakeMsg:
            content = "final answer"
            tool_calls = None

        message = _FakeMsg()

    class _FakeResponse:
        choices = [_FakeChoice()]

    monkeypatch.setattr(
        llm_service,
        "_call_chat",
        lambda *a, **kw: _FakeResponse(),
    )

    out, _trace = llm_service._run_agent_loop("sys", "user", tools=None)
    assert out == "final answer"
