"""tests/test_submit_memgraph_resilience.py — submit survives Memgraph outage.

Before this fix, a Memgraph failure inside `submit_transaction` would raise
mid-route, causing a 500 even though the Postgres insert was already
committed. After the fix, Memgraph writes are best-effort: the row stays in
`log_current` and the graph is allowed to lag.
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


def test_submit_survives_memgraph_failure(client: TestClient):
    """Memgraph raises → 200 + log_id present, Postgres insert was called."""
    body = {
        "user_id": 999,
        "merchant_name": "TestMerchant",
        "amount": 100.0,
        "hour": 14,
        "mcc": "5411",
        "zip": "10001",
        "is_online": False,
        "use_chip": True,
        "has_error": False,
    }
    cookies = _auth_cookie(client)
    captured = {"called": False}
    fake_log_id = 12345

    def _fake_insert_log(tx_data):
        captured["called"] = True
        return fake_log_id

    with (
        patch("api.routes.transactions.db_service.get_tx_count_by_user", return_value=5),
        patch("api.routes.transactions.db_service.get_merchant_fraud_rate", return_value=0.1),
        patch("api.routes.transactions.db_service.insert_log", side_effect=_fake_insert_log),
        patch(
            "api.routes.transactions.memgraph_service.insert_new_transaction",
            side_effect=RuntimeError("memgraph is down"),
        ),
    ):
        res = client.post("/api/transactions/submit", json=body, cookies=cookies)

    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["success"] is True
    assert payload["log_id"] == fake_log_id
    assert captured["called"] is True
