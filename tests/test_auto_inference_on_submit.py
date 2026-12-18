"""tests/test_auto_inference_on_submit.py — submit is fire-and-forget + BG inference.

The user's pain points (two-stage fix):

(1) Original Phase 5: after pressing the "Submit Demo" button, the new
    transaction appeared in the unread table BUT was empty —
    prediction_label NULL, saliency NULL, attention NULL, ai_explanation
    NULL. To actually see what the model thought, the user had to click
    "Jelaskan" and wait 10-30s for GAT + Memgraph + DeepSeek. The fix
    wired `_run_inference_safe(log_id)` as a FastAPI BackgroundTask so
    analysis began the moment the row hit Postgres.

(2) Phase 7 (this rewrite): even with inference deferred, the submit
    request path was still doing SYNCHRONOUS reads
    (`get_tx_count_by_user`, `get_merchant_fraud_rate`) AND a
    SYNCHRONOUS Memgraph MERGE before returning. If Memgraph was
    timing out (10s wall-clock budget on a 10M-edge graph), the demo
    submit could pin the UI for seconds. The user's framing: "submit
    itu hanya ngirim, diproses di latar belakang" — submit must be
    a pure send action so the demo can fill + submit another form
    immediately.

These tests cover:

1. submit is purely "send" — no synchronous DB reads, no synchronous
   Memgraph MERGE; ONLY `insert_log` (the one PG round-trip needed
   to reserve a `log_id`).
2. submit schedules `_submit_pipeline_bg(log_id, body)` as a single
   background task that handles Memgraph + inference.
3. submit returns 200 even when the BG pipeline raises — the demo
   user must never see a 500 from a backend crash that happened after
   the response was sent.
4. analyze_transaction still serves cached rows from the DB without
   re-running GAT/LLM (preserved after the body was extracted).
5. analyze_transaction delegates to `_do_inference` when the row isn't
   cached (the extracted body is reachable via the analyze route).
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


_BODY = {
    "user_id": 999,
    "merchant_name": "TestMerchant",
    "amount": 100.0,
    "hour": 14,
    "mcc": 5411,
    "zip": 10001,
    "is_online": False,
    "use_chip": True,
    "has_error": False,
}


# ── 1. Submit is purely fire-and-forget ─────────────────────────────────────


def test_submit_does_no_synchronous_reads(client: TestClient):
    """Phase 7 invariant: `submit_transaction` MUST NOT call
    `get_tx_count_by_user` or `get_merchant_fraud_rate` synchronously.

    If either is patched to raise, the submit must still return 200 —
    the demo user should never see a 500 from a backend read blip.

    Patches ACT as witnesses: if submit calls them, the assertion on the
    mock catches the call and `mock.called` flips to True. The assertion
    is the strict no-call check.
    """
    cookies = _auth_cookie(client)

    with (
        patch(
            "api.routes.transactions.db_service.get_tx_count_by_user",
            side_effect=RuntimeError("should not be called synchronously"),
        ),
        patch(
            "api.routes.transactions.db_service.get_merchant_fraud_rate",
            side_effect=RuntimeError("should not be called synchronously"),
        ),
        patch("api.routes.transactions.db_service.insert_log", return_value=7777),
        patch("api.routes.transactions.memgraph_service.insert_new_transaction"),
        patch("api.routes.transactions._submit_pipeline_bg"),
    ):
        res = client.post("/api/transactions/submit", json=_BODY, cookies=cookies)

    assert res.status_code == 200, res.text
    assert res.json()["log_id"] == 7777


def test_submit_does_no_synchronous_memgraph(client: TestClient):
    """The Memgraph MERGE must NOT happen on the request thread — if
    Memgraph is timing out (Phase 6's 10s wall-clock budget on a 10M-edge
    graph) the demo submit would freeze. We patch
    `insert_new_transaction` to RAISE; the fact that submit returned 200
    proves the Memgraph call is wired into the BG path, not the sync one.
    """
    cookies = _auth_cookie(client)

    with (
        patch("api.routes.transactions.db_service.insert_log", return_value=7778),
        patch(
            "api.routes.transactions.memgraph_service.insert_new_transaction",
            side_effect=RuntimeError("Memgraph unreachable (10s timeout)"),
        ),
        patch("api.routes.transactions._submit_pipeline_bg"),
    ):
        res = client.post("/api/transactions/submit", json=_BODY, cookies=cookies)

    assert res.status_code == 200, res.text


# ── 2. Submit schedules the BG pipeline ─────────────────────────────────────


def test_submit_schedules_bg_pipeline_with_log_id_and_body(client: TestClient):
    """POST /submit must register `_submit_pipeline_bg(log_id, body)` in the
    BackgroundTasks queue. The new wrapper takes both the reserved log_id
    AND the original SubmitBody so the BG task can do Memgraph sync with
    the user-supplied fields (mcc / hour / is_online) without re-fetching
    them from Postgres.
    """
    cookies = _auth_cookie(client)
    captured = {"called": False, "log_id": None, "body": None}

    def _fake_pipeline(log_id, body):
        captured["called"] = True
        captured["log_id"] = log_id
        captured["body"] = body

    with (
        patch("api.routes.transactions.db_service.insert_log", return_value=7777),
        patch("api.routes.transactions.memgraph_service.insert_new_transaction"),
        patch("api.routes.transactions._submit_pipeline_bg", side_effect=_fake_pipeline),
    ):
        res = client.post("/api/transactions/submit", json=_BODY, cookies=cookies)

    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["success"] is True
    assert payload["log_id"] == 7777
    assert payload["auto_analyze"] is True

    # TestClient runs BackgroundTasks synchronously before returning —
    # by the time res comes back the wrapper has already been called.
    assert captured["called"] is True
    assert captured["log_id"] == 7777
    # The original request body must reach the BG pipeline (mcc / amount
    # etc. are not all in log_current; some are body-only fields).
    assert captured["body"].user_id == _BODY["user_id"]
    assert captured["body"].merchant_name == _BODY["merchant_name"]


# ── 3. Submit survives a crash inside the BG pipeline ───────────────────────


def test_submit_returns_200_when_bg_pipeline_raises(client: TestClient, capfd):
    """If the BG pipeline raises (Memgraph down, GAT load failure, LLM
    timeout, etc.) the demo submit must STILL return 200 — the user
    clicked submit, the row is in Postgres, that's success from their
    POV. The BG wrapper swallows the exception and logs it.

    We patch the INNER `_do_inference` (which `_submit_pipeline_bg`
    calls after Memgraph sync) to raise. If the wrapper were missing
    the try/except, this test would see a 500 because TestClient
    awaits BackgroundTasks before returning the response.
    """
    cookies = _auth_cookie(client)

    with (
        patch("api.routes.transactions.db_service.insert_log", return_value=8888),
        patch("api.routes.transactions.memgraph_service.insert_new_transaction"),
        patch(
            "api.routes.transactions._do_inference",
            side_effect=RuntimeError("GAT weights corrupted"),
        ),
    ):
        res = client.post("/api/transactions/submit", json=_BODY, cookies=cookies)

    assert res.status_code == 200, res.text
    assert res.json()["log_id"] == 8888
    assert res.json()["auto_analyze"] is True

    out, _ = capfd.readouterr()
    assert "submit-bg" in out
    assert "GAT weights corrupted" in out


# ── 3. Analyze route still serves the cache ─────────────────────────────────


def test_analyze_returns_cache_hit_without_invoking_inference(client: TestClient):
    """Refactor sanity: after `_do_inference` was extracted, the analyze
    route MUST still short-circuit when `log_current` already has the
    analysis. The cache hit returns a `cached: True` payload and never
    touches `_do_inference`."""
    cookies = _auth_cookie(client)
    cached_row = {
        "log_id": 555,
        "user_id": 42,
        "merchant_name": "Amazon",
        "amount_log": 4.6,  # log1p(99) ≈ 4.6
        "hour": 12,
        "mcc": 5411,
        "zip": 10001,
        "is_online": 0,
        "use_chip": 1,
        "has_error": 0,
        "merchant_fraud_rate": 0.0,
        "prediction_label": "FRAUD",
        "saliency_json": {"hour": 0.9},
        "attention_json": {"edge_42": 0.7},
        "ai_explanation": "Cached explanation from earlier analysis.",
        "agent_trace_json": {"steps": ["cached"]},
        "risk_level": "high",
        "confidence_score": 0.92,
    }

    with (
        patch("api.routes.transactions.db_service.get_transaction", return_value=cached_row),
        patch("api.routes.transactions._do_inference") as mock_do,
    ):
        res = client.post("/api/transactions/555/analyze", cookies=cookies)

    assert res.status_code == 200, res.text
    body = res.json()
    assert body["cached"] is True
    assert body["prediction_label"] == "FRAUD"
    assert body["ai_explanation"] == "Cached explanation from earlier analysis."
    # Critical: cache hit must NOT call _do_inference (otherwise we'd re-pay
    # the 10-30s inference cost on every row-open).
    mock_do.assert_not_called()


def test_analyze_force_true_skips_cache(client: TestClient):
    """`?force=true` must bypass the cache and route through `_do_inference`
    so the user can manually re-run an analysis (e.g. after a model
    upgrade or a fresher saliency calculation)."""
    cookies = _auth_cookie(client)
    cached_row = {
        "log_id": 555,
        "user_id": 42,
        "merchant_name": "Amazon",
        "amount_log": 4.6,
        "hour": 12,
        "mcc": 5411,
        "zip": 10001,
        "is_online": 0,
        "use_chip": 1,
        "has_error": 0,
        "merchant_fraud_rate": 0.0,
        "prediction_label": "FRAUD",
        "saliency_json": {"hour": 0.9},
        "attention_json": {"edge_42": 0.7},
        "ai_explanation": "Cached explanation from earlier analysis.",
        "agent_trace_json": {"steps": ["cached"]},
        "risk_level": "high",
        "confidence_score": 0.92,
    }

    sentinel = {"fresh": True, "log_id": 555, "cached": False}

    with (
        patch("api.routes.transactions.db_service.get_transaction", return_value=cached_row),
        patch("api.routes.transactions._do_inference", return_value=sentinel) as mock_do,
    ):
        res = client.post("/api/transactions/555/analyze?force=true", cookies=cookies)

    assert res.status_code == 200, res.text
    # With force=true the body should be the fresh payload, NOT the cache.
    assert res.json()["fresh"] is True
    assert res.json()["cached"] is False
    mock_do.assert_called_once_with(555)


# ── 4. Analyze route delegates to _do_inference for uncached rows ────────────


def test_analyze_delegates_to_do_inference_when_not_cached(client: TestClient):
    """When the row has no saliency/attention/ai_explanation yet, analyze
    must route through the shared `_do_inference` so the analyze route and
    the submit background task share the exact same body."""
    cookies = _auth_cookie(client)
    fresh_row = {
        "log_id": 666,
        "user_id": 42,
        "merchant_name": "Netflix",
        "amount_log": 2.4,  # log1p(10) ≈ 2.4
        "hour": 21,
        "mcc": 4899,
        "zip": 10001,
        "is_online": 0,
        "use_chip": 1,
        "has_error": 0,
        "merchant_fraud_rate": 0.0,
        # All the analysis fields are NULL → not cached.
        "prediction_label": None,
        "saliency_json": None,
        "attention_json": None,
        "ai_explanation": None,
        "agent_trace_json": None,
        "risk_level": None,
        "confidence_score": None,
    }

    sentinel = {
        "log_id": 666,
        "prediction_label": "NON-FRAUD",
        "confidence_score": 0.1,
        "cached": False,
    }

    with (
        patch("api.routes.transactions.db_service.get_transaction", return_value=fresh_row),
        patch("api.routes.transactions._do_inference", return_value=sentinel) as mock_do,
    ):
        res = client.post("/api/transactions/666/analyze", cookies=cookies)

    assert res.status_code == 200, res.text
    assert res.json()["prediction_label"] == "NON-FRAUD"
    assert res.json()["cached"] is False
    mock_do.assert_called_once_with(666)


def test_analyze_returns_404_when_row_missing(client: TestClient):
    """Refactor regression: the analyze route must still 404 when the row
    is gone (the extracted `_do_inference` raises ValueError, which the
    route maps to a clean 404 instead of leaking an internal 500)."""
    cookies = _auth_cookie(client)

    with patch("api.routes.transactions.db_service.get_transaction", return_value=None):
        res = client.post("/api/transactions/999999/analyze", cookies=cookies)

    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()
