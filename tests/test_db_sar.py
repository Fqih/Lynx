"""tests/test_db_sar.py — Tests for SAR report DB helpers (reports table).

Exercises:
- ensure_reports_schema: DDL is idempotent and references log_current.log_id
- insert_sar_report: UPSERT writes sar_json (8-key dict) and returns report id
- insert_sar_report: second call for same log_id updates existing row
- get_sar_report_by_log_id: returns parsed dict + metadata
- get_sar_report_by_id: returns parsed dict + metadata
- get_sar_report_by_log_id: returns None when not found
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch


from services import db_service


# ── Fake psycopg2 plumbing ────────────────────────────────────────────────────


class _FakeCursor:
    def __init__(self, fetchall_rows=None, fetchone_row=None):
        self._fetchall_rows = fetchall_rows or []
        self._fetchone_row = fetchone_row
        self.executed: list[str] = []
        self.executed_params: list[tuple] = []
        self._lastrowid = 42  # default returned for INSERT ... RETURNING id

    def execute(self, sql: str, params: tuple = ()) -> None:
        self.executed.append(sql)
        self.executed_params.append(params)
        # SELECTs respect fetchone_row / fetchall_rows set by caller.
        # INSERTs hit RETURNING — we return _lastrowid.
        if sql.lstrip().upper().startswith("INSERT") and "RETURNING" in sql.upper():
            self._fetchone_row = (self._lastrowid,)

    def fetchall(self) -> list[tuple]:
        return list(self._fetchall_rows)

    def fetchone(self) -> tuple | None:
        return self._fetchone_row

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeConn:
    def __init__(self, cursor: _FakeCursor):
        self._cursor = cursor

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass


def _make_ctx(cursor: _FakeCursor):
    @contextmanager
    def _ctx():
        try:
            yield _FakeConn(cursor)
        finally:
            pass

    return _ctx


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_ensure_reports_schema_creates_table_referencing_log_current_log_id():
    """Schema DDL must reference log_current(log_id) — the existing PK."""
    cursor = _FakeCursor()
    captured_sqls: list[str] = []

    original_execute = cursor.execute

    def spy_execute(sql, params=()):
        captured_sqls.append(sql)
        return original_execute(sql, params)

    cursor.execute = spy_execute  # type: ignore[assignment]

    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        db_service.ensure_reports_schema()

    joined = "\n".join(captured_sqls).upper()
    assert "CREATE TABLE IF NOT EXISTS REPORTS" in joined
    assert "LOG_CURRENT(LOG_ID)" in joined, "must FK to log_current.log_id"
    assert "ON DELETE CASCADE" in joined
    assert "SAR_JSON" in joined
    assert "STATUS" in joined
    assert "PDF_GENERATED_AT" in joined
    assert "UNIQUE(LOG_ID)" in joined


def test_ensure_reports_schema_is_idempotent():
    """Running twice must not raise — IF NOT EXISTS makes it safe."""
    cursor = _FakeCursor()
    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        db_service.ensure_reports_schema()
        db_service.ensure_reports_schema()  # second call should be no-op


def test_insert_sar_report_issues_upsert_with_jsonb():
    """insert_sar_report must issue INSERT … ON CONFLICT (log_id) DO UPDATE."""
    sar = {
        "subject": "user 1 / merchant A",
        "activity_overview": "tx at 02:14",
        "suspicion_reason": "saliency high",
        "amount_involved": "Rp 5jt",
        "time_pattern": "02:14",
        "network_analysis": "3 neighbors",
        "action_taken": "hold",
        "recommendation": "TOLAK",
    }
    cursor = _FakeCursor()
    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        report_id = db_service.insert_sar_report(log_id=7, sar=sar)

    sql = " ".join(cursor.executed)
    assert "INSERT INTO REPORTS" in sql.upper()
    assert "ON CONFLICT (LOG_ID)" in sql.upper()
    assert "DO UPDATE" in sql.upper()
    assert report_id == 42


def test_insert_sar_report_returns_int():
    """Return type must be int (the report id from RETURNING)."""
    cursor = _FakeCursor()
    sar = {
        k: "x"
        for k in (
            "subject",
            "activity_overview",
            "suspicion_reason",
            "amount_involved",
            "time_pattern",
            "network_analysis",
            "action_taken",
            "recommendation",
        )
    }
    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        result = db_service.insert_sar_report(log_id=99, sar=sar)
    assert isinstance(result, int)


def test_insert_sar_report_passes_sar_as_jsonb_param():
    """sar dict must be wrapped in psycopg2 Json for JSONB column."""
    from psycopg2.extras import Json as _Json  # noqa: F401  (sanity import)

    cursor = _FakeCursor()
    sar = {
        "subject": "s",
        "activity_overview": "a",
        "suspicion_reason": "r",
        "amount_involved": "am",
        "time_pattern": "t",
        "network_analysis": "n",
        "action_taken": "act",
        "recommendation": "rec",
    }
    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        db_service.insert_sar_report(log_id=11, sar=sar)

    # Find the params for the INSERT statement
    insert_params = None
    for sql, params in zip(cursor.executed, cursor.executed_params):
        if sql.lstrip().upper().startswith("INSERT"):
            insert_params = params
            break
    assert insert_params is not None
    # Params tuple: (log_id, jsonb, status, error_message)
    # The JSONB param should be a psycopg2 Json wrapper (or compatible)

    assert isinstance(insert_params[1], _Json), (
        f"expected Json wrapper, got {type(insert_params[1])}"
    )
    assert insert_params[1].adapted == sar


def test_get_sar_report_by_log_id_returns_parsed_dict():
    """fetchone row must be unpacked into a dict with sar_json parsed."""
    import json as _json

    sar = {"subject": "x", "activity_overview": "y"}
    row = (
        5,  # id
        7,  # log_id
        _json.dumps(sar),  # sar_json (JSONB returned as str by psycopg2 default)
        "completed",  # status
        None,  # error_message
        "2026-08-02 10:00:00",  # generated_at
        None,  # pdf_generated_at
    )
    cursor = _FakeCursor(fetchone_row=row)
    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        result = db_service.get_sar_report_by_log_id(log_id=7)

    assert result is not None
    assert result["id"] == 5
    assert result["log_id"] == 7
    assert result["sar"] == sar
    assert result["status"] == "completed"


def test_get_sar_report_by_log_id_returns_none_when_not_found():
    cursor = _FakeCursor(fetchone_row=None)
    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        result = db_service.get_sar_report_by_log_id(log_id=999)
    assert result is None


def test_get_sar_report_by_id_returns_parsed_dict():
    import json as _json

    sar = {"subject": "via id", "recommendation": "TOLAK"}
    row = (12, 7, _json.dumps(sar), "completed", None, "2026-08-02", None)
    cursor = _FakeCursor(fetchone_row=row)
    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        result = db_service.get_sar_report_by_id(report_id=12)
    assert result is not None
    assert result["id"] == 12
    assert result["sar"] == sar


def test_get_sar_report_by_id_returns_none_when_not_found():
    cursor = _FakeCursor(fetchone_row=None)
    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        result = db_service.get_sar_report_by_id(report_id=9999)
    assert result is None


def test_mark_sar_pdf_generated_updates_timestamp():
    """After successful PDF export, pdf_generated_at must be set."""
    cursor = _FakeCursor()
    with patch.object(db_service, "get_conn", _make_ctx(cursor)):
        db_service.mark_sar_pdf_generated(log_id=7)

    sql = " ".join(cursor.executed).upper()
    assert "UPDATE REPORTS" in sql
    assert "PDF_GENERATED_AT = NOW()" in sql
    assert "WHERE LOG_ID" in sql
