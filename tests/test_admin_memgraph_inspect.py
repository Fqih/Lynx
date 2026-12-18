"""tests/test_admin_memgraph_inspect.py — operator endpoints for Memgraph.

Covers the two inspection endpoints added in Phase 6 to diagnose the
VPS-side timeouts without scraping `[Memgraph]` log lines:

  GET  /api/admin/memgraph-index-check    SHOW INDEX INFO + replay DDL
  GET  /api/admin/trace-cache             snapshot of the per-user cache
  POST /api/admin/trace-cache/clear       drop everything (force-reindex)

These all require auth (same JWT cookie as the rest of the API) and
must never blow up if Memgraph is unreachable — every external call
is wrapped in try/except and the operator-facing response degrades
to "unknown" / "skipped" rather than 500.
"""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient


def _auth_cookie(client: TestClient) -> dict:
    res = client.post(
        "/api/auth/login",
        json={"username": "demo", "password": "demo-pass"},
    )
    assert res.status_code == 200, f"login failed: {res.text}"
    return {"lynx_token": res.cookies["lynx_token"]}


# ── 1. Auth gating ──────────────────────────────────────────────────────────


def test_memgraph_index_check_requires_auth(client: TestClient):
    """No cookie → 401. Same gate as the other admin routes."""
    res = client.get("/api/admin/memgraph-index-check")
    assert res.status_code == 401


def test_trace_cache_info_requires_auth(client: TestClient):
    res = client.get("/api/admin/trace-cache")
    assert res.status_code == 401


def test_trace_cache_clear_requires_auth(client: TestClient):
    res = client.post("/api/admin/trace-cache/clear")
    assert res.status_code == 401


# ── 2. memgraph-index-check: 8 indexes reported ──────────────────────────────


def test_index_check_reports_eight_indexes(client: TestClient):
    """The DDL list has 8 entries; even if Memgraph is unreachable, the
    endpoint must return 8 rows (one per DDL) so the operator sees every
    potential parse error."""
    cookies = _auth_cookie(client)

    # Memgraph is not running in the test environment. Both `SHOW INDEX
    # INFO` and the replay CREATE INDEX will raise — the endpoint must
    # still produce 8 rows.
    fake_index = iter([{"index name": "User.userId"}, {"index name": "TRANSACTION.hour"}])

    def fake_run(query, **kwargs):
        # SHOW INDEX INFO returns either the existing list or raises
        if "SHOW INDEX INFO" in query:
            return list(fake_index)
        return []

    with (
        patch("api.routes.admin.memgraph_service._run_query", side_effect=fake_run),
        patch("api.routes.admin.memgraph_service._run_query_unbounded"),
    ):
        res = client.get("/api/admin/memgraph-index-check", cookies=cookies)

    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ok"] is True
    assert len(body["indexes"]) == 8
    # The 8 labels must match the DDL the service generates on first
    # connect — drift here would silently skip an index on the next boot.
    expected_labels = {
        "User.userId",
        "User.fraud_rate",
        "Merchant.name",
        "Merchant.fraud_rate",
        "TRANSACTION.label",
        "TRANSACTION.hour",
        "TRANSACTION.is_fraud",
        "TRANSACTION.log_id",
    }
    seen_labels = {row["label"] for row in body["indexes"]}
    assert seen_labels == expected_labels


def test_index_check_reports_existing_index_status(client: TestClient):
    """When SHOW INDEX INFO contains the label string, status='exists'
    and the replay path is skipped (no CREATE attempt)."""
    cookies = _auth_cookie(client)

    # ALL 8 indexes pre-exist → every row should be 'exists'. The "name"
    # key in each row is the index name; our `label in str(row)` check
    # matches on substring so the fixture MUST keep "TRANSACTION" unique
    # (a single "TRANSACTION" row would also match TRANSACTION.hour via
    # substring — that's a real-world false-positive we don't simulate
    # here because Memgraph names edge indexes distinctly).
    fake_index = [
        {"name": "User.userId"},
        {"name": "User.fraud_rate"},
        {"name": "Merchant.name"},
        {"name": "Merchant.fraud_rate"},
        {"name": "TRANSACTION.label"},
        {"name": "TRANSACTION.hour"},
        {"name": "TRANSACTION.is_fraud"},
        {"name": "TRANSACTION.log_id"},
    ]

    def fake_run(query, **kwargs):
        if "SHOW INDEX INFO" in query:
            return fake_index
        raise AssertionError(f"unexpected _run_query: {query}")

    with (
        patch("api.routes.admin.memgraph_service._run_query", side_effect=fake_run),
        patch("api.routes.admin.memgraph_service._run_query_unbounded") as mock_unbounded,
    ):
        res = client.get("/api/admin/memgraph-index-check", cookies=cookies)

    assert res.status_code == 200, res.text
    body = res.json()
    assert all(r["status"] == "exists" for r in body["indexes"]), (
        f"non-exists rows: {[r for r in body['indexes'] if r['status'] != 'exists']}"
    )
    mock_unbounded.assert_not_called()


def test_index_check_surfaces_replay_error(client: TestClient):
    """Regression: a `CREATE EDGE INDEX ON :TRANSACTION;` line in `_INDEX_DDL`
    used to crash the first-connect path with a Memgraph-community parse
    error. The fix was to use `CREATE INDEX ON :TRANSACTION(label);`
    (property index on the edge) instead. This test guards against the
    buggy DDL ever sneaking back in.

    If somebody reverts to `CREATE EDGE INDEX`, the response will carry
    a row whose `ddl` contains `CREATE EDGE INDEX` — we fail loudly."""
    cookies = _auth_cookie(client)

    def fake_run(query, **kwargs):
        if "SHOW INDEX INFO" in query:
            return []  # no existing index for any label
        raise AssertionError(f"unexpected _run_query: {query}")

    with (
        patch("api.routes.admin.memgraph_service._run_query", side_effect=fake_run),
        patch("api.routes.admin.memgraph_service._run_query_unbounded"),
    ):
        res = client.get("/api/admin/memgraph-index-check", cookies=cookies)

    assert res.status_code == 200, res.text
    body = res.json()
    bad = [r for r in body["indexes"] if "CREATE EDGE INDEX" in r["ddl"]]
    assert bad == [], (
        "Memgraph community rejects `CREATE EDGE INDEX ON :TRANSACTION;` "
        "(no property list = unsupported). Use `CREATE INDEX ON "
        ":TRANSACTION(label);` (property index on the edge) instead. "
        f"Offending row(s): {bad}"
    )


# ── 3. trace-cache inspection ───────────────────────────────────────────────


def test_trace_cache_info_returns_size_and_keys(client: TestClient):
    """GET /trace-cache returns the snapshot from the in-memory cache."""
    cookies = _auth_cookie(client)

    import services.memgraph_service as svc

    svc.clear_trace_cache()
    svc._trace_cache_set(("trace_user_memgraph", 42, None), "x", ttl=120)
    svc._trace_cache_set(("get_bfs_neighbors", 42, 2), "y", ttl=120)

    try:
        res = client.get("/api/admin/trace-cache", cookies=cookies)
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["ok"] is True
        assert body["size"] == 2
        assert body["ttl_sec"] == 120.0
        # Both keys are present, in list form
        keys = {tuple(k) for k in body["keys"]}
        assert ("trace_user_memgraph", 42, None) in keys
        assert ("get_bfs_neighbors", 42, 2) in keys
    finally:
        svc.clear_trace_cache()


def test_trace_cache_info_empty(client: TestClient):
    """Empty cache returns size=0 and the remainders are 0.0."""
    cookies = _auth_cookie(client)

    import services.memgraph_service as svc

    svc.clear_trace_cache()

    res = client.get("/api/admin/trace-cache", cookies=cookies)
    assert res.status_code == 200
    body = res.json()
    assert body["size"] == 0
    assert body["oldest_ttl_remaining"] == 0.0
    assert body["newest_ttl_remaining"] == 0.0
    assert body["keys"] == []


# ── 4. trace-cache/clear ────────────────────────────────────────────────────


def test_trace_cache_clear_drops_all_entries(client: TestClient):
    """POST /trace-cache/clear returns the count cleared."""
    cookies = _auth_cookie(client)

    import services.memgraph_service as svc

    svc.clear_trace_cache()
    svc._trace_cache_set(("trace_user_memgraph", 1, None), "a", ttl=120)
    svc._trace_cache_set(("trace_user_memgraph", 2, None), "b", ttl=120)
    svc._trace_cache_set(("get_bfs_neighbors", 1, 2), "c", ttl=120)
    assert svc._trace_cache_stats()["size"] == 3

    res = client.post("/api/admin/trace-cache/clear", cookies=cookies)
    assert res.status_code == 200, res.text
    assert res.json()["cleared"] == 3
    assert svc._trace_cache_stats()["size"] == 0
    svc.clear_trace_cache()


def test_trace_cache_clear_on_empty_is_zero(client: TestClient):
    """Clearing an empty cache must not error — return 0 and 200."""
    cookies = _auth_cookie(client)

    import services.memgraph_service as svc

    svc.clear_trace_cache()

    res = client.post("/api/admin/trace-cache/clear", cookies=cookies)
    assert res.status_code == 200
    assert res.json()["cleared"] == 0
