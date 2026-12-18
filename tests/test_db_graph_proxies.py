"""tests/test_db_graph_proxies.py — Agent tools' Postgres fallbacks for BFS / degree.

The DeepSeek analyst agent's `get_bfs_neighbors` and `get_degree_centrality`
tools used to call Memgraph, which is empty after a container restart.
These tests pin the Postgres-backed implementations in `db_service.py` and
the rewired tool handlers in `llm_service.py`.
"""

from __future__ import annotations

from contextlib import contextmanager


from services import db_service, llm_service


class _FakeCursor:
    def __init__(self, fetchall_rows=None, fetchone_row=None):
        self._fetchall_rows = fetchall_rows or []
        self._fetchone_row = fetchone_row
        self.executed: list[str] = []
        self.executed_params: list[tuple] = []

    def execute(self, sql, params=()):
        self.executed.append(sql)
        self.executed_params.append(params)

    def fetchone(self):
        return self._fetchone_row

    def fetchall(self):
        return self._fetchall_rows

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeConn:
    def __init__(self, cursor):
        self._c = cursor

    def cursor(self):
        return self._c

    def commit(self):
        pass

    def rollback(self):
        pass


def _ctx(cursor):
    @contextmanager
    def _c():
        try:
            yield _FakeConn(cursor)
        finally:
            pass

    return _c


# ── get_user_neighbors_from_db (depth=1) ────────────────────────────────────


def test_get_user_neighbors_from_db_depth1_returns_merchants(monkeypatch):
    """Depth=1 lists merchants the user has transacted with, ordered by tx count."""
    cursor = _FakeCursor(
        fetchall_rows=[
            ("Amazon", 5),
            ("Walmart", 2),
            ("Target", 1),
        ]
    )
    monkeypatch.setattr("services.db_service.get_conn", _ctx(cursor))

    out = db_service.get_user_neighbors_from_db(user_id=42, depth=1)

    assert out.startswith("BFS (1-hop) Neighbor Analysis:")
    assert "Merchant_Amazon | hop=1 | paths=5" in out
    assert "Merchant_Walmart | hop=1 | paths=2" in out
    assert "Merchant_Target | hop=1 | paths=1" in out


def test_get_user_neighbors_from_db_depth1_isolated(monkeypatch):
    cursor = _FakeCursor(fetchall_rows=[])
    monkeypatch.setattr("services.db_service.get_conn", _ctx(cursor))

    out = db_service.get_user_neighbors_from_db(user_id=99, depth=1)
    assert out == "BFS (1-hop): Tidak ada neighbor ditemukan — user isolated."


# ── get_user_neighbors_from_db (depth>=2) ───────────────────────────────────


def test_get_user_neighbors_from_db_depth2_returns_merchants_and_users(monkeypatch):
    """Depth=2 lists direct merchants first, then other users via shared merchants."""
    cur = _FakeCursor()
    cur._fetchall_rows = [  # second query (depth-1 merchants)
        ("Amazon", 5),
    ]
    monkeypatch.setattr("services.db_service.get_conn", _ctx(cur))

    out = db_service.get_user_neighbors_from_db(user_id=42, depth=2)

    # depth=2 query used the WITH clause
    assert any("WITH user_merchants AS" in s for s in cur.executed)
    assert "BFS (2-hop) Neighbor Analysis:" in out


def test_get_user_neighbors_from_db_depth_clamps_to_3(monkeypatch):
    """depth > 3 is clamped to 3 (cost-controlled for SQL)."""
    cur = _FakeCursor()
    cur._fetchall_rows = [("Amazon", 5)]
    monkeypatch.setattr("services.db_service.get_conn", _ctx(cur))

    out = db_service.get_user_neighbors_from_db(user_id=42, depth=10)
    # clamped to 3
    assert "(3-hop)" in out


# ── get_degree_centrality_from_db ──────────────────────────────────────────


def test_get_degree_centrality_from_db_basic(monkeypatch):
    """User degree + merchant degree + shared count ranking."""
    cur = _FakeCursor(fetchone_row=(15,))  # user_deg=15
    monkeypatch.setattr("services.db_service.get_conn", _ctx(cur))

    out = db_service.get_degree_centrality_from_db(user_id=42, merchant_name="Amazon")

    assert out.startswith("Degree Centrality Analysis:")
    assert "User_42 | deg=15" in out
    assert "Merchant 'Amazon'" in out
    # 3 queries: user_deg, merch_deg, shared
    assert len([s for s in cur.executed]) == 3


# ── Agent tool handlers in llm_service ────────────────────────────────────


def test_agent_tool_bfs_uses_db(monkeypatch):
    """`_tool_get_bfs_neighbors` now calls db_service — not memgraph_service."""
    captured = {}

    def _fake_get_user_neighbors_from_db(uid, depth):
        captured["uid"] = uid
        captured["depth"] = depth
        return "BFS (2-hop) Neighbor Analysis:\n  - User_7 | hop=2 | paths=3"

    monkeypatch.setattr(
        "services.db_service.get_user_neighbors_from_db",
        _fake_get_user_neighbors_from_db,
    )

    out = llm_service._tool_get_bfs_neighbors(user_id=42, depth=2)
    assert out["user_id"] == 42
    assert out["depth"] == 2
    assert "User_7 | hop=2 | paths=3" in out["neighbors"]
    assert captured == {"uid": 42, "depth": 2}


def test_agent_tool_degree_centrality_uses_db(monkeypatch):
    captured = {}

    def _fake_get_degree_centrality_from_db(uid, mname):
        captured["uid"] = uid
        captured["mname"] = mname
        return "Degree Centrality Analysis:\n  User_42 | deg=4 → DC=MEDIUM | Merchant 'X' | deg=8 → DC=MEDIUM | shared=2"

    monkeypatch.setattr(
        "services.db_service.get_degree_centrality_from_db",
        _fake_get_degree_centrality_from_db,
    )

    out = llm_service._tool_get_degree_centrality(user_id=42, merchant_name="Amazon")
    assert out["user_id"] == 42
    assert out["merchant_name"] == "Amazon"
    assert "User_42 | deg=4" in out["centrality"]
    assert captured == {"uid": 42, "mname": "Amazon"}


def test_agent_tool_bfs_returns_error_on_failure(monkeypatch):
    """If the db call raises, the tool reports an error dict (not a traceback)."""

    def _explode(*a, **kw):
        raise RuntimeError("db down")

    monkeypatch.setattr("services.db_service.get_user_neighbors_from_db", _explode)
    out = llm_service._tool_get_bfs_neighbors(user_id=1, depth=2)
    assert "error" in out
    assert "db down" in out["error"]


def test_agent_tool_degree_centrality_returns_error_on_failure(monkeypatch):
    def _explode(*a, **kw):
        raise RuntimeError("connection refused")

    monkeypatch.setattr("services.db_service.get_degree_centrality_from_db", _explode)
    out = llm_service._tool_get_degree_centrality(user_id=1, merchant_name="X")
    assert "error" in out
    assert "connection refused" in out["error"]
