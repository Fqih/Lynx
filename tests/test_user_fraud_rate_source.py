"""tests/test_user_fraud_rate_source.py — `get_user_fraud_rate` returns (rate, source).

The source tag lets the UI distinguish:
  - 'transactions' → from historical Kaggle table
  - 'log_current'  → demo-only (no historical data, demo count > 0)
  - 'empty'        → no history at all
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch


def _fake_conn(side_effects):
    """Build a mock psycopg2 connection whose fetchone() returns each side_effect."""
    fake_cur = MagicMock()
    fake_cur.fetchone.side_effect = side_effects
    fake_conn = MagicMock()
    fake_conn.__enter__.return_value.cursor.return_value.__enter__.return_value = fake_cur
    return fake_conn


def test_user_only_in_transactions_source():
    """Historical user → source='transactions'."""
    with patch("services.db_service.get_conn", return_value=_fake_conn([(10, 2), (0, 0)])):
        from services.db_service import get_user_fraud_rate

        rate, source = get_user_fraud_rate(user_id=42)
    assert rate == 0.2
    assert source == "transactions"


def test_demo_only_user_source():
    """User only exists in log_current (demo submit) → source='log_current'."""
    with patch("services.db_service.get_conn", return_value=_fake_conn([(0, 0), (3, 1)])):
        from services.db_service import get_user_fraud_rate

        rate, source = get_user_fraud_rate(user_id=210205)
    assert rate == 1 / 3
    assert source == "log_current"


def test_empty_user_source():
    """User has no transactions and no demo → source='empty', rate 0.0."""
    with patch("services.db_service.get_conn", return_value=_fake_conn([(0, 0), (0, 0)])):
        from services.db_service import get_user_fraud_rate

        rate, source = get_user_fraud_rate(user_id=999)
    assert rate == 0.0
    assert source == "empty"


def test_combined_counts():
    """Historical 8/40 + demo 2/5 → 10/45 = 0.2222..., source='transactions'
    (historical count is larger)."""
    with patch("services.db_service.get_conn", return_value=_fake_conn([(40, 8), (5, 2)])):
        from services.db_service import get_user_fraud_rate

        rate, source = get_user_fraud_rate(user_id=1)
    assert abs(rate - 10 / 45) < 1e-9
    assert source == "transactions"


def test_demo_dominates_source_label():
    """If demo count exceeds historical, source='log_current'."""
    with patch("services.db_service.get_conn", return_value=_fake_conn([(1, 0), (100, 50)])):
        from services.db_service import get_user_fraud_rate

        rate, source = get_user_fraud_rate(user_id=1)
    assert source == "log_current"
