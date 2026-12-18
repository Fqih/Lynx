"""tests/test_db_llm_logs.py — Tests for the ai_request_logs DB helpers.

Exercises:
- get_llm_usage_from_db: empty table returns None aggregate + empty by_model
- get_llm_usage_from_db: two-model rows produce correct per-model split
- ensure_ai_request_logs_schema: DDL is idempotent (CREATE TABLE/INDEX IF NOT EXISTS)
- insert_llm_request_log: smoke test against a fake connection
"""

from __future__ import annotations

from contextlib import contextmanager


from services import db_service


class _FakeCursor:
    """Mimics psycopg2's cursor just enough for the helpers under test."""

    def __init__(self, fetchall_rows=None, fetchone_row=None):
        self._fetchall_rows = fetchall_rows or []
        self._fetchone_row = fetchone_row
        self.executed: list[str] = []
        self.executed_params: list[tuple] = []

    # psycopg2 cursor API ────────────────────────────────────────────────────
    def execute(self, sql: str, params: tuple = ()) -> None:
        self.executed.append(sql)
        self.executed_params.append(params)

    def fetchall(self) -> list[tuple]:
        return list(self._fetchall_rows)

    def fetchone(self) -> tuple | None:
        return self._fetchone_row

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeConn:
    """Mimics a psycopg2 connection; tracks DDL/DML via the cursor.

    `cursor()` is a method (matches psycopg2's API).
    """

    def __init__(self, cursor: _FakeCursor):
        self._cursor = cursor

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass


def _fake_conn(*, fetchall_rows=None, fetchone_row=None, issued: list[str] | None = None):
    """Build a context-manager conn whose cursor can record execute() calls.

    - `fetchall_rows` / `fetchone_row` are returned by the cursor's fetch methods.
    - `issued` (if provided) collects every SQL string execute()d, useful for
      asserting DDL was issued.
    """
    cursor = _FakeCursor(fetchall_rows=fetchall_rows, fetchone_row=fetchone_row)

    @contextmanager
    def _ctx():
        try:
            yield _FakeConn(cursor)
        finally:
            pass

    if issued is not None:
        original_execute = cursor.execute

        def recording_execute(sql: str, params: tuple = ()) -> None:
            issued.append(sql)
            original_execute(sql, params)

        cursor.execute = recording_execute  # type: ignore[assignment]

    return _ctx


# ── get_llm_usage_from_db ────────────────────────────────────────────────────


def test_get_llm_usage_from_db_empty(monkeypatch):
    """No rows → aggregate fields are None, by_model is {}."""
    monkeypatch.setattr(
        "services.db_service.get_conn",
        _fake_conn(fetchall_rows=[]),
    )
    out = db_service.get_llm_usage_from_db(days=30)

    assert out["by_model"] == {}
    assert out["prompt_tokens"] is None
    assert out["completion_tokens"] is None
    assert out["total_tokens"] is None
    assert out["cost_usd"] is None
    assert out["requests_total"] is None
    assert out["requests_success"] is None
    assert out["requests_error"] is None
    assert out["avg_latency_ms"] is None


def test_get_llm_usage_from_db_two_models(monkeypatch):
    """Two models → correct per-model split and aggregate totals."""
    # (model, rt, rs, re, prompt_tokens, completion_tokens, total_tokens,
    #  cost_usd, latency_n, avg_duration_ms)
    rows = [
        ("deepseek-chat", 10, 9, 1, 1000, 500, 1500, 0.00028, 9, 200.0),
        ("deepseek-reasoner", 3, 3, 0, 900, 450, 1350, 0.00148, 3, 800.0),
    ]
    monkeypatch.setattr(
        "services.db_service.get_conn",
        _fake_conn(fetchall_rows=rows),
    )

    out = db_service.get_llm_usage_from_db(days=30)

    # Per-model split
    assert set(out["by_model"]) == {"deepseek-chat", "deepseek-reasoner"}
    v3 = out["by_model"]["deepseek-chat"]
    r1 = out["by_model"]["deepseek-reasoner"]
    assert v3["requests_total"] == 10
    assert v3["requests_success"] == 9
    assert v3["requests_error"] == 1
    assert v3["total_tokens"] == 1500
    assert abs(v3["cost_usd"] - 0.00028) < 1e-6
    assert v3["avg_latency_ms"] == 200.0

    assert r1["requests_total"] == 3
    assert r1["requests_error"] == 0
    assert r1["total_tokens"] == 1350
    assert abs(r1["cost_usd"] - 0.00148) < 1e-6
    assert r1["avg_latency_ms"] == 800.0

    # Aggregate totals
    assert out["requests_total"] == 13
    assert out["requests_success"] == 12
    assert out["requests_error"] == 1
    assert out["total_tokens"] == 2850
    assert out["prompt_tokens"] == 1900
    assert out["completion_tokens"] == 950
    assert abs(out["cost_usd"] - 0.00176) < 1e-6

    # Weighted-average latency: (9*200 + 3*800) / 12 = (1800+2400)/12 = 350
    assert abs(out["avg_latency_ms"] - 350.0) < 0.01


# ── ensure_ai_request_logs_schema ────────────────────────────────────────────


def test_ensure_ai_request_logs_schema_calls(monkeypatch):
    """ensure_ai_request_logs_schema issues CREATE TABLE + CREATE INDEX."""
    issued: list[str] = []
    monkeypatch.setattr(
        "services.db_service.get_conn",
        _fake_conn(issued=issued),
    )

    db_service.ensure_ai_request_logs_schema()

    sqls = " | ".join(issued)
    assert "CREATE TABLE IF NOT EXISTS ai_request_logs" in sqls
    assert "idx_ai_logs_created_at" in sqls
    assert "idx_ai_logs_model" in sqls
    assert "idx_ai_logs_status" in sqls


# ── insert_llm_request_log smoke test ─────────────────────────────────────────


def test_insert_llm_request_log_returns_id(monkeypatch):
    """Insert path returns log_id from RETURNING clause."""
    cursor = _FakeCursor(fetchone_row=(7,))

    @contextmanager
    def _ctx():
        try:
            yield _FakeConn(cursor)
        finally:
            pass

    monkeypatch.setattr("services.db_service.get_conn", _ctx)

    out_id = db_service.insert_llm_request_log(
        model="deepseek-chat",
        caller="analyst",
        status="success",
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.001,
        duration_ms=250,
        log_current_id=42,
    )
    assert out_id == 7
    assert any("INSERT INTO ai_request_logs" in s for s in cursor.executed)
