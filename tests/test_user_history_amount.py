"""tests/test_user_history_amount.py — `get_user_history` must return raw $.

Bug repro: `log_current` stores `amount_log = log1p(amount)`. The old
implementation aliased `amount_log` as `amount` and the dashboard rendered
`$3.624608` instead of `$37.46`. Fix: `expm1()` back to raw in `get_user_history`.
"""

from __future__ import annotations

import math
from unittest.mock import patch

from services import db_service


def test_user_history_converts_amount_log_to_dollars():
    """amount_log column → raw dollar amount (rounded to cents)."""
    fake_rows = [
        # (log_id, merchant_name, amount_log, is_fraud, ts, risk, review)
        (101, "Amazon", math.log1p(37.46), 0, None, "LOW", None),
        (102, "Netflix", math.log1p(15.99), 0, None, "LOW", None),
        (103, "Stripe", math.log1p(1234.50), 1, None, "HIGH", "rejected"),
    ]
    fake_cur = (
        patch("services.db_service.get_conn")
        .start()
        .return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
    )
    fake_cur.fetchall.return_value = fake_rows

    try:
        out = db_service.get_user_history(user_id=654)
    finally:
        patch.stopall()

    assert len(out) == 3
    assert out[0]["merchant_name"] == "Amazon"
    assert out[0]["amount"] == 37.46, f"expected $37.46, got {out[0]['amount']}"
    assert out[1]["amount"] == 15.99
    assert out[2]["amount"] == 1234.50
    # amount_log must not leak through as a key
    assert "amount_log" not in out[0]
    # fraud flag preserved
    assert out[2]["is_fraud"] == 1
    assert out[2]["review_status"] == "rejected"


def test_user_history_handles_null_amount_log():
    fake_rows = [
        (201, "Mystery", None, 0, None, "LOW", None),
    ]
    fake_cur = (
        patch("services.db_service.get_conn")
        .start()
        .return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
    )
    fake_cur.fetchall.return_value = fake_rows

    try:
        out = db_service.get_user_history(user_id=1)
    finally:
        patch.stopall()

    # Null amount_log → $0.00 (not crash, not None)
    assert out[0]["amount"] == 0.0
