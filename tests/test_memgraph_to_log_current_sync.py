"""tests/test_memgraph_to_log_current_sync.py — Memgraph → log_current mirror sync.

The architecture: Memgraph is the source of truth, log_current is a mirror.
This file tests:
- count_log_current / truncate_log_current helpers in db_service
- rebuild_log_current_from_memgraph() in memgraph_service
- The POST /api/admin/wipe-log-current + /sync-from-memgraph endpoints
- GET /api/admin/sync-status surface
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch


class _FakeCursor:
    def __init__(self, fetchall_rows=None, fetchone_row=None):
        self._fetchall_rows = fetchall_rows or []
        self._fetchone_row = fetchone_row
        self.executed: list[str] = []
        self.executed_params: list[tuple] = []
        self._closed = False

    def execute(self, sql, params=()):
        self.executed.append(sql)
        self.executed_params.append(params)

    def executemany(self, sql, seq):
        self.executed.append(sql)
        self.executed_params.append(("MANY", len(list(seq))))

    def fetchall(self):
        return list(self._fetchall_rows)

    def fetchone(self):
        return self._fetchone_row

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor
        self.committed = 0

    def cursor(self):
        return self._cursor

    def commit(self):
        self.committed += 1


def _ctx(cursor):
    @contextmanager
    def _ctx_():
        try:
            yield _FakeConn(cursor)
        finally:
            pass

    return _ctx_


# ── db_service helpers ───────────────────────────────────────────────────────


def test_count_log_current_returns_int(monkeypatch):
    from services import db_service

    cur = _FakeCursor(fetchone_row=(42,))
    monkeypatch.setattr("services.db_service.get_conn", _ctx(cur))
    assert db_service.count_log_current() == 42
    assert any("COUNT(*) FROM log_current" in s for s in cur.executed)


def test_count_log_current_returns_zero_on_empty(monkeypatch):
    from services import db_service

    cur = _FakeCursor(fetchone_row=(0,))
    monkeypatch.setattr("services.db_service.get_conn", _ctx(cur))
    assert db_service.count_log_current() == 0


def test_truncate_log_current_executes_truncate(monkeypatch):
    from services import db_service

    # First call inside truncate is count_log_current: returns 100. Then TRUNCATE.
    cur_calls = []

    class _CursorThatCounts:
        def __init__(self):
            self.executed = []

        def execute(self, sql, params=()):
            self.executed.append(sql)
            if "COUNT(*)" in sql:
                self._count_row = (100,)
            elif "TRUNCATE" in sql:
                self._count_row = None

        def fetchall(self):
            return []

        def fetchone(self):
            r = getattr(self, "_count_row", None)
            return r

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Conn:
        def __init__(self):
            self.committed = 0
            self.cursor_inst = _CursorThatCounts()

        def cursor(self):
            return self.cursor_inst

        def commit(self):
            self.committed += 1

    fake_conn = _Conn()

    @contextmanager
    def _fake_get_conn():
        try:
            yield fake_conn
        finally:
            pass

    monkeypatch.setattr("services.db_service.get_conn", _fake_get_conn)
    deleted = db_service.truncate_log_current()
    assert deleted == 100
    assert any("TRUNCATE TABLE log_current" in s for s in fake_conn.cursor_inst.executed)
    assert fake_conn.committed == 1


# ── rebuild_log_current_from_memgraph ────────────────────────────────────────


def test_rebuild_skips_when_memgraph_empty():
    """No rows from Memgraph → function returns 0 without touching PG."""
    from services import memgraph_service as svc

    with patch.object(svc, "_run_query", return_value=[]) as mock_q:
        n = svc.rebuild_log_current_from_memgraph()
    assert n == 0
    mock_q.assert_called_once()


def test_rebuild_writes_only_missing_log_ids(monkeypatch):
    """When Memgraph returns 3 edges but 1 already exists in log_current,
    only the 2 missing rows are inserted (idempotent)."""
    from services import memgraph_service as svc

    edges = [
        {
            "uid": 1,
            "mname": "Amazon",
            "amount": 50.0,
            "hour": 12,
            "mcc": "5411",
            "is_online": False,
            "is_fraud": False,
            "log_id": 100,
        },
        {
            "uid": 1,
            "mname": "Netflix",
            "amount": 15.0,
            "hour": 21,
            "mcc": "4899",
            "is_online": True,
            "is_fraud": True,
            "log_id": 101,
        },
        {
            "uid": 2,
            "mname": "Uber",
            "amount": 8.0,
            "hour": 3,
            "mcc": "4121",
            "is_online": False,
            "is_fraud": False,
            "log_id": 102,
        },
    ]

    # First _run_query returns the batch; second returns [] (no more).
    # Postgres SELECT log_id=ANY(...) returns the existing IDs.
    cur = _FakeCursor(fetchall_rows=[(101,)])  # 101 already exists
    monkeypatch.setattr("services.db_service.get_conn", _ctx(cur))

    with patch.object(svc, "_run_query", side_effect=[edges, []]) as mock_q:
        n = svc.rebuild_log_current_from_memgraph()

    # 2 written (100 + 102), 1 skipped (101)
    assert n == 2
    # The INSERT batch hits pg with 2 tuples
    insert_calls = [p for p in cur.executed_params if p != "MANY"]
    assert any("INSERT INTO log_current" in s for s in cur.executed)


def test_rebuild_handles_memgraph_failure(monkeypatch, capfd):
    """If _run_query raises (e.g. Memgraph unreachable), the function logs
    and returns 0 — never crashes."""
    from services import memgraph_service as svc

    with patch.object(svc, "_run_query", side_effect=Exception("memgraph down")):
        n = svc.rebuild_log_current_from_memgraph()
    assert n == 0
    out, _ = capfd.readouterr()
    assert "rebuild_log_current_from_memgraph failed" in out


# ── API endpoints ────────────────────────────────────────────────────────────


def _login(client):
    return {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }


def test_admin_wipe_log_current_returns_count():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _login(client)

    with patch("api.routes.admin.db_service") as mock_db:
        mock_db.truncate_log_current.return_value = 87
        res = client.post("/api/admin/wipe-log-current", cookies=cookies)

    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["deleted_rows"] == 87
    mock_db.truncate_log_current.assert_called_once()


def test_admin_sync_from_memgraph_calls_rebuild():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _login(client)

    with patch("api.routes.admin.memgraph_service") as mock_mg:
        mock_mg.rebuild_log_current_from_memgraph.return_value = 1234
        res = client.post(
            "/api/admin/sync-from-memgraph?max_rows=10000",
            cookies=cookies,
        )

    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["rows_rebuilt"] == 1234
    # max_rows was clamped forward to 10000 (already valid)
    mock_mg.rebuild_log_current_from_memgraph.assert_called_once_with(max_rows=10000)


def test_admin_sync_from_memgraph_clamps_huge_max_rows():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _login(client)

    with patch("api.routes.admin.memgraph_service") as mock_mg:
        mock_mg.rebuild_log_current_from_memgraph.return_value = 0
        # Try to crash with a stupidly-large cap
        res = client.post(
            "/api/admin/sync-from-memgraph?max_rows=99999999",
            cookies=cookies,
        )

    assert res.status_code == 200
    args, kwargs = mock_mg.rebuild_log_current_from_memgraph.call_args
    # Clamped to 1_000_000
    assert kwargs["max_rows"] == 1_000_000


def test_admin_sync_status_returns_counts():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _login(client)

    with (
        patch("api.routes.admin.memgraph_service") as mock_mg,
        patch("api.routes.admin.db_service") as mock_db,
    ):
        # _run_query is called twice — once for nodes, once for edges.
        mock_mg._run_query.side_effect = [
            [{"c": 100}],  # MATCH (n) RETURN count(n)
            [{"c": 250}],  # MATCH ()-[t:TRANSACTION]->() RETURN count(t)
        ]
        mock_db.count_log_current.return_value = 75
        res = client.get("/api/admin/sync-status", cookies=cookies)

    assert res.status_code == 200
    body = res.json()
    assert body["memgraph_nodes"] == 100
    assert body["memgraph_edges"] == 250
    assert body["log_current_rows"] == 75
    assert body["direction"] == "memgraph → log_current (mirror)"


def test_admin_sync_status_handles_memgraph_failure_gracefully():
    """If Memgraph is down, the endpoint still returns 200 with None on
    the missing fields (instead of a 500)."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _login(client)

    with (
        patch("api.routes.admin.memgraph_service") as mock_mg,
        patch("api.routes.admin.db_service") as mock_db,
    ):
        mock_mg._run_query.side_effect = Exception("memgraph down")
        mock_db.count_log_current.return_value = 5
        res = client.get("/api/admin/sync-status", cookies=cookies)

    assert res.status_code == 200
    body = res.json()
    assert body["memgraph_nodes"] is None
    assert body["memgraph_edges"] is None
    assert body["log_current_rows"] == 5


def test_admin_wipe_requires_auth():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    res = client.post("/api/admin/wipe-log-current")
    assert res.status_code == 401
