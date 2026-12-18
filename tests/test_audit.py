"""Unit tests for audit DB helpers + CSV builder (no live DB)."""

from services import db_service


def test_build_audit_where_clause_includes_required_filters():
    """get_audit_transactions must always restrict to approved/rejected."""
    from unittest.mock import patch

    captured: dict = {}

    class _Col:
        def __init__(self, name):
            self.name = name

    class _Cur:
        # Real psycopg2 cursors expose .description after execute(); tests must too
        # since the implementation reads it after fetchall().
        description = (
            _Col("log_id"),
            _Col("user_id"),
            _Col("merchant_name"),
            _Col("amount_log"),
            _Col("prediction_label"),
            _Col("confidence_score"),
            _Col("risk_level"),
            _Col("review_status"),
            _Col("reviewed_by"),
            _Col("reviewed_at"),
            _Col("ai_explanation"),
        )

        def execute(self, sql, params):
            captured["sql"] = sql
            captured["params"] = params
            return self

        def fetchone(self):
            return (3,)

        def fetchall(self):
            return []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Conn:
        def cursor(self):
            return _Cur()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    with patch.object(db_service, "get_conn", lambda: _Conn()):
        db_service.get_audit_transactions(review_status="approved", page=1, per_page=10)

    sql = captured["sql"].lower()
    assert "review_status" in sql
    assert "'approved'" in sql or "'rejected'" in sql
    assert "limit" in sql
    assert "offset" in sql


def test_build_audit_where_clause_search_q():
    """Search `q` should ILIKE against user_id, merchant_name."""
    from unittest.mock import patch

    captured: dict = {}

    class _Col:
        def __init__(self, name):
            self.name = name

    class _Cur:
        description = (
            _Col("log_id"),
            _Col("user_id"),
            _Col("merchant_name"),
            _Col("amount_log"),
            _Col("prediction_label"),
            _Col("confidence_score"),
            _Col("risk_level"),
            _Col("review_status"),
            _Col("reviewed_by"),
            _Col("reviewed_at"),
            _Col("ai_explanation"),
        )

        def execute(self, sql, params):
            captured["sql"] = sql
            captured["params"] = params
            return self

        def fetchone(self):
            return (0,)

        def fetchall(self):
            return []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Conn:
        def cursor(self):
            return _Cur()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    with patch.object(db_service, "get_conn", lambda: _Conn()):
        db_service.get_audit_transactions(q="netflix", page=1, per_page=10)

    sql = captured["sql"].lower()
    assert "ilike" in sql
    assert any("%netflix%" in str(p) for p in captured["params"])
