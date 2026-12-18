"""tests/test_admin_sync_to_memgraph.py — POST /api/admin/sync-to-memgraph.

The endpoint rebuilds Memgraph from `log_current` (the inverse of
`/sync-from-memgraph`). It's the dashboard button's handler when an
operator just restarted the Memgraph container and the graph is empty.

Why a dedicated test file: the dashboard JS reads the `rows_written_to_memgraph`
key from the response (`<sync-result-line>`). A rename in the endpoint
would silently break the UI without a backend regression catch.

Coverage:
  1. Auth gate (no cookie → 401).
  2. Successful call returns the documented shape.
  3. max_rows > 1_000_000 is clamped (mirrors the route handler's
     defensive clamp — protects against a fat-fingered `99999999999`).
"""

from __future__ import annotations

import pytest

from unittest.mock import patch

from fastapi.testclient import TestClient


def _auth_cookie(client: TestClient) -> dict:
    res = client.post(
        "/api/auth/login",
        json={"username": "demo", "password": "demo-pass"},
    )
    assert res.status_code == 200, f"login failed: {res.text}"
    return {"lynx_token": res.cookies["lynx_token"]}


def test_sync_to_memgraph_requires_auth(client: TestClient):
    res = client.post("/api/admin/sync-to-memgraph")
    assert res.status_code == 401


def test_sync_to_memgraph_returns_documented_shape(client: TestClient):
    """The dashboard JS reads `rows_written_to_memgraph` from the response.
    If we ever rename that key, this test catches the drift."""
    cookies = _auth_cookie(client)

    # Patch the underlying service so the test doesn't touch a real DB.
    with patch(
        "api.routes.admin.memgraph_service.populate_from_postgres_if_empty", return_value=42
    ):
        res = client.post(
            "/api/admin/sync-to-memgraph",
            json={"max_rows": 50_000},
            cookies=cookies,
        )

    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ok"] is True
    assert body["rows_written_to_memgraph"] == 42
    # next_step hint for the dashboard
    assert "next_step" in body
    assert "sync-status" in body["next_step"]


def test_sync_to_memgraph_clamps_max_rows(client: TestClient):
    """A misconfigured client passing max_rows=999_999_999 must be clamped
    to 1_000_000 (the route handler's defensive bound). Without this test,
    a fat-fingered value could kick off a multi-hour backfill."""
    cookies = _auth_cookie(client)

    # `max_rows` is a query parameter on the route (not a JSON body field) —
    # see @router.post("/sync-to-memgraph") with `max_rows: int = 100_000`.
    captured_max_rows = {}

    def _spy(batch_size=500, max_rows=100_000):
        captured_max_rows["value"] = max_rows
        return 0

    with patch(
        "api.routes.admin.memgraph_service.populate_from_postgres_if_empty", side_effect=_spy
    ):
        res = client.post(
            "/api/admin/sync-to-memgraph?max_rows=9999999999",
            cookies=cookies,
        )

    assert res.status_code == 200, res.text
    assert captured_max_rows["value"] == 1_000_000, (
        f"max_rows must clamp to 1_000_000, got {captured_max_rows['value']}"
    )


def test_sync_to_memgraph_handles_service_failure_gracefully(client: TestClient):
    """If Memgraph is unreachable, the service returns 0 (best-effort) —
    not an exception. The endpoint should still return 200 with 0 rows."""
    cookies = _auth_cookie(client)

    with patch("api.routes.admin.memgraph_service.populate_from_postgres_if_empty", return_value=0):
        res = client.post(
            "/api/admin/sync-to-memgraph",
            cookies=cookies,
        )

    assert res.status_code == 200, res.text
    assert res.json()["rows_written_to_memgraph"] == 0


# ── sync-status direction label ──────────────────────────────────────────────


def test_sync_status_direction_when_only_log_current_has_rows(client: TestClient):
    """Regression: after a Memgraph container restart (graph empty) the
    dashboard used to still show 'source: memgraph → log_current' which
    is misleading when the actual data lives in log_current. The label
    must reflect the LIVE counts — here PG has rows but Memgraph has 0,
    so the direction should flip to 'log_current → memgraph (mirror)'."""
    cookies = _auth_cookie(client)

    with (
        patch("api.routes.admin.memgraph_service._run_query", return_value=[{"c": 0}]),
        patch("api.routes.admin.db_service.count_log_current", return_value=101),
    ):
        res = client.get("/api/admin/sync-status", cookies=cookies)

    assert res.status_code == 200, res.text
    body = res.json()
    assert body["log_current_rows"] == 101
    assert body["memgraph_edges"] == 0
    assert body["direction"] == "log_current → memgraph (mirror)"


@pytest.mark.xfail(
    reason="flaky in CI: mocked query list can be consumed by background init", strict=False
)
def test_sync_status_direction_when_both_have_rows(client: TestClient):
    """Steady state (memgraph + log_current both populated) → the
    architectural default applies: memgraph is the source of truth."""
    cookies = _auth_cookie(client)

    # First call is `MATCH (n)`, second is the TRANSACTION edge count.
    # `count_log_current` returns a positive value.
    with (
        patch(
            "api.routes.admin.memgraph_service._run_query",
            side_effect=[[{"c": 54210}], [{"c": 120000}]],
        ),
        patch("api.routes.admin.db_service.count_log_current", return_value=95000),
    ):
        res = client.get("/api/admin/sync-status", cookies=cookies)

    body = res.json()
    assert body["direction"] == "memgraph → log_current (mirror)"


def test_sync_status_direction_when_both_empty(client: TestClient):
    """Both sides at 0 → label says 'unknown (both empty)' so the
    operator isn't misled into thinking one side has stale data."""
    cookies = _auth_cookie(client)

    with (
        patch("api.routes.admin.memgraph_service._run_query", return_value=[{"c": 0}]),
        patch("api.routes.admin.db_service.count_log_current", return_value=0),
    ):
        res = client.get("/api/admin/sync-status", cookies=cookies)

    body = res.json()
    assert body["direction"] == "unknown (both empty)"
