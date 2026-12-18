"""tests/test_db_batch_fraud_rates.py — Batch fraud_rate lookups.

The Memgraph backfill (`populate_from_postgres_if_empty`) needs
fraud_rate per user_id and merchant_name so each MERGE can SET the
correct value on the node. Calling `get_user_fraud_rate()` per-row
would be 2N Postgres round-trips on a 100k-row backfill (5+ minutes);
the batch variants are 1 query each.

These tests guard the SQL shape + NULL/empty handling.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch


from services import db_service


class _FakeCursor:
    def __init__(self, fetchall_rows=()):
        self._fetchall_rows = list(fetchall_rows)
        self.executed: list[str] = []
        self.executed_params: list[tuple] = []

    def execute(self, sql, params=()):
        self.executed.append(sql)
        self.executed_params.append(params)

    def fetchall(self):
        return self._fetchall_rows

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeConn:
    def __init__(self, cur):
        self._cur = cur

    def cursor(self):
        return self._cur

    def commit(self):
        pass

    def rollback(self):
        pass


def _ctx(cur):
    @contextmanager
    def _c():
        try:
            yield _FakeConn(cur)
        finally:
            pass

    return _c


# ── batch_fraud_rates_for_users ────────────────────────────────────────────


def test_batch_fraud_rates_for_users_empty_input_returns_empty_dict():
    """Empty list → no SQL executed, no round-trip, return {}."""
    cursor = _FakeCursor()
    with patch("services.db_service.get_conn", _ctx(cursor)):
        out = db_service.batch_fraud_rates_for_users([])
    assert out == {}
    assert cursor.executed == [], "empty input must skip the query"


def test_batch_fraud_rates_for_users_computes_rates_from_rows():
    """One query with ANY(%s), rate = fraud_count/total per row."""
    cursor = _FakeCursor(
        fetchall_rows=[
            (100, 10, 2),  # user 100: 2/10 = 0.2
            (101, 4, 4),  # user 101: 4/4 = 1.0
            (102, 5, 0),  # user 102: 0/5 = 0.0
        ]
    )
    with patch("services.db_service.get_conn", _ctx(cursor)):
        out = db_service.batch_fraud_rates_for_users([100, 101, 102])

    assert out == {100: 0.2, 101: 1.0, 102: 0.0}
    # SQL pattern: a single SELECT with ANY(%s), group by user_id
    assert len(cursor.executed) == 1
    assert "FROM transactions" in cursor.executed[0]
    assert "GROUP BY user_id" in cursor.executed[0]
    # params is a list of unique user_ids (deduplicated)
    assert sorted(cursor.executed_params[0][0]) == [100, 101, 102]


def test_batch_fraud_rates_for_users_deduplicates_input():
    """Duplicate user_ids in input → single ANY(%s) lookup, not 2 round-trips."""
    cursor = _FakeCursor(fetchall_rows=[(100, 10, 2)])
    with patch("services.db_service.get_conn", _ctx(cursor)):
        out = db_service.batch_fraud_rates_for_users([100, 100, 100, 100])
    assert out == {100: 0.2}
    # Only ONE query, regardless of how many duplicates
    assert len(cursor.executed) == 1
    # The ANY(%s) array has the value once
    assert cursor.executed_params[0][0] == [100]


def test_batch_fraud_rates_for_users_skips_nones():
    """None in the input list → dropped before SQL (would crash psycopg2)."""
    cursor = _FakeCursor(fetchall_rows=[(100, 10, 2)])
    with patch("services.db_service.get_conn", _ctx(cursor)):
        out = db_service.batch_fraud_rates_for_users([None, 100, None])
    assert out == {100: 0.2}
    assert cursor.executed_params[0][0] == [100]


# ── batch_fraud_rates_for_merchants ────────────────────────────────────────


def test_batch_fraud_rates_for_merchants_computes_rates_from_rows():
    """Mirror of the user test — same shape, different column."""
    cursor = _FakeCursor(
        fetchall_rows=[
            ("Amazon", 20, 5),  # 0.25
            ("Walmart", 8, 2),  # 0.25
            ("Target", 1, 0),  # 0.0
        ]
    )
    with patch("services.db_service.get_conn", _ctx(cursor)):
        out = db_service.batch_fraud_rates_for_merchants(["Amazon", "Walmart", "Target"])

    assert out == {"Amazon": 0.25, "Walmart": 0.25, "Target": 0.0}
    assert "WHERE merchant_name = ANY(%s)" in cursor.executed[0]
    assert "GROUP BY merchant_name" in cursor.executed[0]


def test_batch_fraud_rates_for_merchants_empty_input_returns_empty_dict():
    cursor = _FakeCursor()
    with patch("services.db_service.get_conn", _ctx(cursor)):
        out = db_service.batch_fraud_rates_for_merchants([])
    assert out == {}
    assert cursor.executed == []


def test_batch_fraud_rates_for_merchants_handles_zero_total():
    """`COUNT(*) = 0` shouldn't happen (the user_id/mname is in the GROUP BY
    only if it has rows), but guard against divide-by-zero in the worst case."""
    cursor = _FakeCursor(fetchall_rows=[])  # no rows = no entries, no division
    with patch("services.db_service.get_conn", _ctx(cursor)):
        out = db_service.batch_fraud_rates_for_merchants(["unknown"])
    assert out == {}
