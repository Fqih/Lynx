"""tests/test_node_detail_endpoint.py — GET /api/stats/node-detail/{node_id}.

Two branches:
  - u_<user_id> → db_service.get_user_tx_history
  - m_<merchant> → db_service.get_merchant_tx_history

Plus: auth required, oversized id rejected.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

from fastapi.testclient import TestClient


def _auth_cookie(client: TestClient) -> dict:
    res = client.post(
        "/api/auth/login",
        json={"username": "demo", "password": "demo-pass"},
    )
    assert res.status_code == 200, f"login failed: {res.text}"
    return {"lynx_token": res.cookies["lynx_token"]}


def test_user_branch_returns_recent_transactions(client: TestClient):
    fake_rows = [
        {
            "log_id": 1,
            "user_id": 42,
            "merchant_name": "Amazon",
            "amount": 50.0,
            "hour": 14,
            "is_online": False,
            "is_fraud": False,
            "prediction_label": None,
            "review_status": None,
            "timestamp": datetime(2026, 7, 30, 14, 0),
        },
    ]
    cookies = _auth_cookie(client)
    with patch("services.db_service.get_user_tx_history", return_value=fake_rows):
        res = client.get("/api/stats/node-detail/u_42?limit=10", cookies=cookies)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["type"] == "user"
    assert body["user_id"] == 42
    assert body["node_id"] == "u_42"
    assert len(body["recent_transactions"]) == 1


def test_merchant_branch_resolves_full_name(client: TestClient):
    fake_rows = [
        {
            "log_id": 7,
            "user_id": 99,
            "merchant_name": "Amazon Very Long Name LLC",
            "amount": 200.0,
            "hour": 9,
            "is_online": True,
            "is_fraud": True,
            "prediction_label": "FRAUD",
            "review_status": "rejected",
            "timestamp": datetime(2026, 7, 30, 9, 0),
        },
    ]
    cookies = _auth_cookie(client)
    with (
        patch("services.db_service.get_merchant_tx_history", return_value=fake_rows) as fake_merch,
        patch("services.db_service.get_conn") as fake_conn,
    ):
        # Return full merchant name when node_id is a 14-char prefix.
        cur = (
            fake_conn.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
        )
        cur.fetchone.return_value = ["Amazon Very Long Name LLC"]
        res = client.get("/api/stats/node-detail/m_Amazon%20Very?limit=10", cookies=cookies)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["type"] == "merchant"
    assert body["merchant_name"] == "Amazon Very Long Name LLC"
    fake_merch.assert_called_once_with("Amazon Very Long Name LLC", limit=10)


def test_oversized_node_id_rejected(client: TestClient):
    cookies = _auth_cookie(client)
    big_id = "u_" + ("1" * 90)
    res = client.get(f"/api/stats/node-detail/{big_id}", cookies=cookies)
    assert res.status_code == 400


def test_requires_auth(client: TestClient):
    res = client.get("/api/stats/node-detail/u_42")
    assert res.status_code == 401


def test_unknown_prefix_returns_error(client: TestClient):
    cookies = _auth_cookie(client)
    res = client.get("/api/stats/node-detail/x_42", cookies=cookies)
    assert res.status_code == 200
    assert "error" in res.json()
