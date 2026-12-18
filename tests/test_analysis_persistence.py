"""tests/test_analysis_persistence.py — Tests for analysis artifact persistence.

Verifies:
- ensure_indexes() migration adds 3 JSONB columns idempotently
- update_analysis() persists saliency/attention/agent_trace as JSONB
- get_transaction() reads JSONB columns and coerces NULL → {}
"""

from __future__ import annotations

from contextlib import contextmanager


from services import db_service


class _FakeCursor:
    """Captures every SQL execute() call so assertions can match against the
    DDL/DML the helper issued.
    """

    def __init__(self, fetchone_row=None):
        self._fetchone_row = fetchone_row
        self.executed: list[str] = []
        self.executed_params: list[tuple] = []

    def execute(self, sql, params=()):
        self.executed.append(sql)
        self.executed_params.append(params)

    def fetchone(self):
        return self._fetchone_row

    def fetchall(self):
        return []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def commit(self):
        pass

    def rollback(self):
        pass


def _fake_ctx(cursor):
    @contextmanager
    def _ctx_():
        try:
            yield _FakeConn(cursor)
        finally:
            pass

    return _ctx_


# ── ensure_indexes migration ─────────────────────────────────────────────────


def test_ensure_indexes_adds_analysis_jsonb_columns(monkeypatch):
    """The columns that endpoints query at request-time live in
    `ensure_critical_columns()` (run synchronously at boot, before the
    background index bootstrap). Without them, get_transaction() can't
    return saved artifacts and the UI re-renders empty charts.
    """
    cursor = _FakeCursor()
    monkeypatch.setattr("services.db_service.get_conn", _fake_ctx(cursor))

    db_service.ensure_critical_columns()

    sqls = " | ".join(cursor.executed)
    assert "ALTER TABLE log_current ADD COLUMN IF NOT EXISTS saliency_json" in sqls
    assert "ALTER TABLE log_current ADD COLUMN IF NOT EXISTS attention_json" in sqls
    assert "ALTER TABLE log_current ADD COLUMN IF NOT EXISTS agent_trace_json" in sqls
    # The GAT latency column is also in this critical set — ensures the
    # /api/monitoring/dashboard fallback path never sees UndefinedColumn.
    assert "ALTER TABLE log_current ADD COLUMN IF NOT EXISTS inference_duration_ms" in sqls


def test_ensure_critical_columns_does_not_touch_indexes(monkeypatch):
    """ensure_critical_columns() must NOT run CREATE INDEX — those are
    slow on cold tables and are deferred to the background bootstrap
    (ensure_indexes). Splitting them is the whole point of the split:
    synchronous column adds at boot, async index build in background.
    """
    cursor = _FakeCursor()
    monkeypatch.setattr("services.db_service.get_conn", _fake_ctx(cursor))

    db_service.ensure_critical_columns()

    sqls = " | ".join(cursor.executed)
    assert "CREATE INDEX" not in sqls, (
        "ensure_critical_columns runs only ALTER TABLE; indexes belong in ensure_indexes"
    )


def test_ensure_indexes_creates_hour_index(monkeypatch):
    """get_full_fraud_graph_from_db() filters by hour_min..hour_max; the
    10M-row `transactions` table needs idx_tx_hour or the planner must
    full-scan to find rows in a time-of-day window."""
    cursor = _FakeCursor()
    monkeypatch.setattr("services.db_service.get_conn", _fake_ctx(cursor))

    db_service.ensure_indexes()

    sqls = " | ".join(cursor.executed)
    assert "CREATE INDEX IF NOT EXISTS idx_tx_hour" in sqls
    assert "ON transactions(hour)" in sqls
    # Same for log_current — the default-view CTE filters hour too.
    assert "CREATE INDEX IF NOT EXISTS idx_log_hour" in sqls
    assert "ON log_current(hour)" in sqls


# ── update_analysis with the 3 new kwargs ─────────────────────────────────────


def test_update_analysis_persists_jsonb_artifacts(monkeypatch):
    """update_analysis must accept saliency/attention/agent_trace kwargs and
    serialize them via the psycopg2 Json adapter (not as plain strings)."""
    cursor = _FakeCursor()
    monkeypatch.setattr("services.db_service.get_conn", _fake_ctx(cursor))

    saliency = {"Amount_log": 0.31, "Hour": 0.18}
    attention = {"user_42": 0.42, "user_7": 0.19}
    agent_trace = {"user_analyst": [{"iteration": 1, "tool_name": "get_user_history"}]}

    db_service.update_analysis(
        log_id=99,
        prediction_label="FRAUD",
        confidence_score=0.87,
        risk_level="high",
        ai_explanation="text",
        saliency=saliency,
        attention=attention,
        agent_trace=agent_trace,
    )

    # UPDATE was issued
    assert any("UPDATE log_current" in s for s in cursor.executed)

    # Find the UPDATE statement and check its params include Json-wrapped dicts
    update_params = None
    for sql, params in zip(cursor.executed, cursor.executed_params):
        if "UPDATE log_current" in sql and "saliency_json" in sql:
            update_params = params
            break
    assert update_params is not None, "UPDATE with JSONB columns not found"

    # params order: prediction, confidence, risk, ai_explanation,
    # saliency_json, attention_json, agent_trace_json, inference_duration_ms, log_id
    sal_param, att_param, tr_param, log_id_param = (
        update_params[4],
        update_params[5],
        update_params[6],
        update_params[8],
    )
    # psycopg2.extras.Json wraps the dict in a Json adapter; adapt.loads roundtrips.
    from psycopg2.extras import Json

    assert sal_param is not None and isinstance(sal_param, Json)
    assert sal_param.adapted == saliency
    assert att_param.adapted == attention
    assert tr_param.adapted == agent_trace
    assert log_id_param == 99


def test_update_analysis_without_artifacts_passes_none(monkeypatch):
    """When the 3 kwargs are not provided, the UPDATE passes NULL for each."""
    cursor = _FakeCursor()
    monkeypatch.setattr("services.db_service.get_conn", _fake_ctx(cursor))

    db_service.update_analysis(
        log_id=1,
        prediction_label="OK",
        confidence_score=0.1,
        risk_level="low",
        ai_explanation="text",
    )

    update_params = next(
        p
        for s, p in zip(cursor.executed, cursor.executed_params)
        if "UPDATE log_current" in s and "saliency_json" in s
    )
    assert update_params[4] is None
    assert update_params[5] is None
    assert update_params[6] is None


# ── get_transaction JSONB coercion ──────────────────────────────────────────


def test_get_transaction_returns_jsonb_artifacts(monkeypatch):
    """When the row has JSONB columns, return them as dicts."""
    cursor = _FakeCursor(
        fetchone_row=(
            42,
            "user_1",
            "merchant_x",
            4.5,
            2.0,  # log_id, user_id, merchant, amount, time_delta
            12,
            3,
            0,
            5411,
            10001,  # hour, dow, weekend, mcc, zip
            1,
            0,
            0,
            0,  # is_online, use_chip, is_swipe, has_error
            5,
            0.05,  # user_tx_count, merchant_fraud_rate
            "FRAUD",
            0.9,
            "high",  # prediction, conf, risk
            "text",  # ai_explanation
            {"Amount_log": 0.3},  # saliency_json
            {"u_1": 0.5},  # attention_json
            {"user_analyst": [{"iter": 1}]},  # agent_trace_json
            None,
            None,
            None,  # review_*
            True,
            "2026-07-29",  # is_notified, detected_at
        )
    )
    monkeypatch.setattr("services.db_service.get_conn", _fake_ctx(cursor))

    out = db_service.get_transaction(42)

    assert out["saliency_json"] == {"Amount_log": 0.3}
    assert out["attention_json"] == {"u_1": 0.5}
    assert out["agent_trace_json"] == {"user_analyst": [{"iter": 1}]}


def test_get_transaction_coerces_null_jsonb_to_empty_dict(monkeypatch):
    """Older rows pre-migration have NULL for the 3 JSONB columns — coerce to {}
    so the UI doesn't have to handle null vs undefined."""
    cursor = _FakeCursor(
        fetchone_row=(
            42,
            "user_1",
            "merchant_x",
            4.5,
            2.0,
            12,
            3,
            0,
            5411,
            10001,
            1,
            0,
            0,
            0,
            5,
            0.05,
            "FRAUD",
            0.9,
            "high",
            "text",
            None,  # saliency_json NULL
            None,  # attention_json NULL
            None,  # agent_trace_json NULL
            None,
            None,
            None,
            True,
            "2026-07-29",
        )
    )
    monkeypatch.setattr("services.db_service.get_conn", _fake_ctx(cursor))

    out = db_service.get_transaction(42)

    assert out["saliency_json"] == {}
    assert out["attention_json"] == {}
    assert out["agent_trace_json"] == {}
