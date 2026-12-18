"""tests/test_tx_detail_bundle.py — single-roundtrip bundle for detail page.

Bug repro: GET /{log_id} was paying 3x Postgres latency (one connection per
query). Fix: get_tx_detail_bundle() runs both queries in a single connection
and returns (history, user_fraud_rate).
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch


def _auth_cookie(client):
    res = client.post(
        "/api/auth/login",
        json={"username": "demo", "password": "demo-pass"},
    )
    return {"lynx_token": res.cookies["lynx_token"]}


def test_bundle_returns_history_and_rate():
    """One call → both rows. amount_log → raw $ conversion applied."""
    fake_history_rows = [
        (101, "Amazon", math.log1p(50.00), 0, None, "LOW", None),
        (102, "Netflix", math.log1p(15.99), 1, None, "HIGH", "rejected"),
    ]
    # history query + historical COUNT + demo COUNT = 3 fetchone/fetchall
    # The bundle runs 3 queries: history (fetchall), hist_count (fetchone),
    # demo_count (fetchone).
    fake_cur = MagicMock()
    fake_cur.fetchall.return_value = fake_history_rows
    # First fetchone = historical (10 total, 2 fraud), second = demo (0, 0)
    fake_cur.fetchone.side_effect = [(10, 2), (0, 0)]
    fake_conn = MagicMock()
    fake_conn.__enter__.return_value.cursor.return_value.__enter__.return_value = fake_cur

    with patch("services.db_service.get_conn", return_value=fake_conn):
        from services.db_service import get_tx_detail_bundle

        history, rate, source = get_tx_detail_bundle(user_id=42)

    # Three queries in one connection: history + 2 counts
    assert fake_cur.execute.call_count == 3
    assert len(history) == 2
    assert history[0]["merchant_name"] == "Amazon"
    assert history[0]["amount"] == 50.00
    assert history[1]["amount"] == 15.99
    assert history[1]["is_fraud"] == 1
    assert rate == 0.2
    assert source == "transactions"


def test_bundle_combines_log_current_when_no_history():
    """User is demo-only (no rows in `transactions`) — bundle still computes
    a rate from `log_current` and labels source='log_current'."""
    fake_cur = MagicMock()
    fake_cur.fetchall.return_value = [(86, "merchant_x", math.log1p(40), 1, None, "HIGH", None)]
    # historical (0, 0), demo (1 total, 1 fraud)
    fake_cur.fetchone.side_effect = [(0, 0), (1, 1)]
    fake_conn = MagicMock()
    fake_conn.__enter__.return_value.cursor.return_value.__enter__.return_value = fake_cur

    with patch("services.db_service.get_conn", return_value=fake_conn):
        from services.db_service import get_tx_detail_bundle

        history, rate, source = get_tx_detail_bundle(user_id=210205)

    assert rate == 1.0  # 1 of 1 demo txns flagged fraud
    assert source == "log_current"


def test_bundle_handles_empty_user():
    """User has no history anywhere → rate 0.0, source 'empty'."""
    fake_cur = MagicMock()
    fake_cur.fetchall.return_value = []
    fake_cur.fetchone.side_effect = [(0, 0), (0, 0)]
    fake_conn = MagicMock()
    fake_conn.__enter__.return_value.cursor.return_value.__enter__.return_value = fake_cur

    with patch("services.db_service.get_conn", return_value=fake_conn):
        from services.db_service import get_tx_detail_bundle

        history, rate, source = get_tx_detail_bundle(user_id=999)

    assert history == []
    assert rate == 0.0
    assert source == "empty"


def test_bundle_handles_null_rate_row():
    """Defensive: COUNT query returns no row at all."""
    fake_cur = MagicMock()
    fake_cur.fetchall.return_value = []
    fake_cur.fetchone.side_effect = [None, None]
    fake_conn = MagicMock()
    fake_conn.__enter__.return_value.cursor.return_value.__enter__.return_value = fake_cur

    with patch("services.db_service.get_conn", return_value=fake_conn):
        from services.db_service import get_tx_detail_bundle

        history, rate, source = get_tx_detail_bundle(user_id=999)

    assert history == []
    assert rate == 0.0
    assert source == "empty"


def test_endpoint_uses_bundle(client):
    """GET /api/transactions/{id} now calls get_tx_detail_bundle once,
    not get_user_history + get_user_fraud_rate separately."""
    cookies = _auth_cookie(client)
    fake_tx = {
        "log_id": 99,
        "user_id": 654,
        "merchant_name": "M1",
        "amount_log": math.log1p(40),
        "time_delta_log": 0.0,
        "hour": 14,
        "day_of_week": 2,
        "is_weekend": 0,
        "mcc": "5411",
        "zip": "10001",
        "is_online": 0,
        "use_chip": 1,
        "is_swipe": 0,
        "has_error": 0,
        "user_tx_count": 5,
        "merchant_fraud_rate": 0.02,
        "prediction_label": None,
        "confidence_score": None,
        "risk_level": None,
        "ai_explanation": "",
        "saliency_json": {},
        "attention_json": {},
        "agent_trace_json": {},
        "review_status": None,
        "reviewed_by": None,
        "reviewed_at": None,
        "is_notified": False,
        "detected_at": None,
    }
    with patch("api.routes.transactions.db_service") as mock_db:
        mock_db.get_transaction.return_value = fake_tx
        mock_db.get_tx_detail_bundle.return_value = ([{"log_id": 1}], 0.3, "transactions")
        res = client.get("/api/transactions/99", cookies=cookies)

    assert res.status_code == 200, res.text
    body = res.json()
    assert body["user_history"] == [{"log_id": 1}]
    assert body["user_fraud_rate"] == 0.3
    assert body["fraud_rate_source"] == "transactions"
    # Bundle called once; legacy fns not called
    mock_db.get_tx_detail_bundle.assert_called_once_with(654)
    mock_db.get_user_history.assert_not_called()
    mock_db.get_user_fraud_rate.assert_not_called()
