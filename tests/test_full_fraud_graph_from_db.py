"""tests/test_full_fraud_graph_from_db.py — single-CTE optimization for the
Postgres fallback used by /api/stats/fraud-graph when Memgraph is empty.

Bug repro: dashboard's "Graf Interaksi User & Merchant" stayed on "Memuat
graph…" while every other panel loaded in under a second. Root cause:
the Postgres fallback ran 3 sequential queries on different connections
(`with db_service.get_conn() as conn` was opened twice), and inside the
edge loop we did a linear `next()` scan over `merchant_nodes` to look up
each merchant's fraud rate — O(N×M) on a 10M-row dataset.

Fix: collapse the 3 queries into one CTE + json_agg round trip; build a
dict for merchant lookup once before the edge loop.

Also covers `get_full_fraud_graph_from_log_current` (the default-view
fallback) and the route's filter-source selection logic.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch


def _make_conn(fetchone_side_effect=None, fetchall_side_effect=None):
    """Build a mock psycopg2 connection with a single cursor."""
    cur = MagicMock()
    if fetchone_side_effect is not None:
        cur.fetchone.side_effect = fetchone_side_effect
    if fetchall_side_effect is not None:
        cur.fetchall.side_effect = fetchall_side_effect
    conn = MagicMock()
    conn.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
    return conn, cur


def test_full_fraud_graph_uses_single_connection():
    """The optimized function must call get_conn() EXACTLY once.

    Before the fix it was called twice (once for users+merchants, once for
    edges). Each open of a Postgres connection on Azure standard tier is
    100-300ms — 2x that overhead was most of the user-visible latency.
    """
    conn, _ = _make_conn(
        fetchone_side_effect=[
            (
                [
                    {"user_id": 1, "tx_count": 10, "fraud_count": 3},
                    {"user_id": 2, "tx_count": 7, "fraud_count": 1},
                ],
                [
                    {"merchant_name": "Amazon", "tx_count": 12, "fraud_count": 4},
                ],
                [
                    {"user_id": 1, "merchant_name": "Amazon", "cnt": 7},
                    {"user_id": 2, "merchant_name": "Amazon", "cnt": 5},
                ],
            ),
        ]
    )

    with patch("services.db_service.get_conn", return_value=conn) as gc:
        from services.db_service import get_full_fraud_graph_from_db

        g = get_full_fraud_graph_from_db()

    # Exactly one get_conn() call — was 2 before the CTE optimization.
    assert gc.call_count == 1, f"expected 1 connection, got {gc.call_count}"
    assert len(g["nodes"]) == 3
    assert len(g["edges"]) == 2


def test_full_fraud_graph_node_shape_matches_memgraph():
    """The returned {nodes, edges} dict must match what
    `memgraph_service.get_full_fraud_graph` returns so the dashboard renders
    identically with either backend."""
    conn, _ = _make_conn(
        fetchone_side_effect=[
            (
                [
                    {"user_id": 100, "tx_count": 20, "fraud_count": 5},
                ],
                [
                    {"merchant_name": "Spotify", "tx_count": 8, "fraud_count": 2},
                ],
                [
                    {"user_id": 100, "merchant_name": "Spotify", "cnt": 8},
                ],
            ),
        ]
    )

    with patch("services.db_service.get_conn", return_value=conn):
        from services.db_service import get_full_fraud_graph_from_db

        g = get_full_fraud_graph_from_db()

    user_node = next(n for n in g["nodes"] if n["type"] == "user")
    merch_node = next(n for n in g["nodes"] if n["type"] == "merchant")

    # User node
    assert user_node["id"] == "u_100"
    assert user_node["label"] == "U_100"
    assert user_node["fraud_rate"] == 5 / 20  # 0.25
    assert user_node["tx_count"] == 20
    # Merchant node carries fraud_count so the tooltip can show it
    assert merch_node["fraud_rate"] == 2 / 8
    assert merch_node["tx_count"] == 8
    assert merch_node["fraud_count"] == 2
    # Edges: weight + is_fraud
    edge = g["edges"][0]
    assert edge["from"] == "u_100"
    assert edge["to"] == "m_Spotify"
    assert edge["weight"] == 8
    assert edge["is_fraud"] is True  # merch has fraud_count > 0


def test_full_fraud_graph_filters_by_min_fraud_rate():
    """`min_fraud_rate=0.5` drops nodes whose rate is below 0.5.

    User 1 has 1/2 = 0.5 (kept). User 2 has 1/10 = 0.1 (dropped).
    Merchant Spotify has 4/8 = 0.5 (kept).
    """
    conn, _ = _make_conn(
        fetchone_side_effect=[
            (
                [
                    {"user_id": 1, "tx_count": 2, "fraud_count": 1},
                    {"user_id": 2, "tx_count": 10, "fraud_count": 1},
                ],
                [
                    {"merchant_name": "Spotify", "tx_count": 8, "fraud_count": 4},
                ],
                [],
            ),
        ]
    )

    with patch("services.db_service.get_conn", return_value=conn):
        from services.db_service import get_full_fraud_graph_from_db

        g = get_full_fraud_graph_from_db(min_fraud_rate=0.5)

    user_ids = {n["id"] for n in g["nodes"] if n["type"] == "user"}
    # User 2 (0.1) must be filtered out
    assert user_ids == {"u_1"}


def test_full_fraud_graph_clamps_unsafe_inputs():
    """Limit/merch_limit/min_fraud_rate/min_tx_count must be clamped — a
    stray query string can't OOM the DB."""
    conn, _ = _make_conn(
        fetchone_side_effect=[
            ([], [], []),
        ]
    )

    with patch("services.db_service.get_conn", return_value=conn) as gc:
        from services.db_service import get_full_fraud_graph_from_db

        get_full_fraud_graph_from_db(
            user_limit=10_000,
            merch_limit=10_000,
            min_fraud_rate=99.0,
            min_tx_count=0,
            hour_min=-5,
            hour_max=99,
        )

    cur = conn.__enter__.return_value.cursor.return_value.__enter__.return_value
    params = cur.execute.call_args[0][1]
    # Clamped values:
    #   hour_min=-5 → 0, hour_max=99 → 23
    #   min_tx_count=0 → 1, user_limit=10000 → 100
    #   min_tx_count=1, merch_limit=10000 → 100
    assert params == (0, 23, 1, 100, 1, 100)


def test_full_fraud_graph_passes_hour_filter_to_sql():
    """The hour_min/hour_max must be in the SQL parameters so the planner
    can use idx_tx_hour and skip rows outside the window. Without this,
    the dashboard's "Jam 12–18" filter would still scan all 10M rows on the
    Postgres fallback path."""
    conn, _ = _make_conn(
        fetchone_side_effect=[
            ([], [], []),
        ]
    )

    with patch("services.db_service.get_conn", return_value=conn):
        from services.db_service import get_full_fraud_graph_from_db

        get_full_fraud_graph_from_db(hour_min=12, hour_max=18)

    cur = conn.__enter__.return_value.cursor.return_value.__enter__.return_value
    params = cur.execute.call_args[0][1]
    assert params[0] == 12
    assert params[1] == 18
    # Verify the SQL contains the BETWEEN hour clause
    sql = cur.execute.call_args[0][0]
    assert "hour BETWEEN %s AND %s" in sql


def test_full_fraud_graph_swaps_inverted_hour_window():
    """hour_min=20 hour_max=8 must be swapped to 8..20 — user picked an
    overnight window by mistake, don't silently return empty."""
    conn, _ = _make_conn(
        fetchone_side_effect=[
            ([], [], []),
        ]
    )

    with patch("services.db_service.get_conn", return_value=conn):
        from services.db_service import get_full_fraud_graph_from_db

        get_full_fraud_graph_from_db(hour_min=20, hour_max=8)

    cur = conn.__enter__.return_value.cursor.return_value.__enter__.return_value
    params = cur.execute.call_args[0][1]
    assert params[0] == 8
    assert params[1] == 20


def test_full_fraud_graph_handles_empty_dataset():
    """Empty Postgres result (cold dataset, no transactions) must return
    empty nodes + empty edges — never crash."""
    conn, _ = _make_conn(fetchone_side_effect=[(None, None, None)])

    with patch("services.db_service.get_conn", return_value=conn):
        from services.db_service import get_full_fraud_graph_from_db

        g = get_full_fraud_graph_from_db()

    assert g == {"nodes": [], "edges": []}


def test_full_fraud_graph_edge_uses_dict_lookup_not_linear_scan():
    """Verify the source no longer has the `next(... for ...)` linear scan.

    This was the second major slowness contributor — for each edge in the
    result set we were doing an O(M) scan through merchant_nodes. With 50
    edges and 100 merchants that's 5,000 string compares per request.

    The fix: build a `dict[merchant_label → fraud_rate]` once before the
    loop and use O(1) dict.get() inside.
    """
    from services import db_service as svc
    import inspect

    src = inspect.getsource(svc.get_full_fraud_graph_from_db)

    # The linear scan pattern — `.id` was the dict-key field before the fix.
    assert "for n in merchant_nodes if n[" not in src, (
        "still doing linear scan; replace with dict lookup before edge loop"
    )
    # The dict lookup must exist
    assert "merch_fraud_lookup" in src
    # And use it via .get() (not __getitem__), so missing merchants don't KeyError
    assert ".get(mname_short" in src


def test_full_fraud_graph_uses_cte_with_json_agg():
    """The optimized SQL must use a single CTE with `json_agg(row_to_json(...))`
    so the 3 aggregates come back in one round trip."""
    from services import db_service as svc
    import inspect

    src = inspect.getsource(svc.get_full_fraud_graph_from_db)
    # CTEs for the pre-filtered slice + 3 aggregates
    assert "WITH filtered_tx AS" in src
    assert "user_agg AS" in src
    assert "merch_agg AS" in src
    assert "edge_agg AS" in src
    # Single round trip via json_agg
    assert "json_agg(row_to_json" in src
    # Single connection (was 2 before the fix)
    assert src.count("get_conn()") == 1


# ── log_current default view ──────────────────────────────────────────────────


def test_log_current_graph_returns_same_shape_as_fraud_graph():
    """The log_current fallback must return the same {nodes, edges} dict the
    dashboard already renders — so the frontend doesn't need to know which
    source the data came from."""
    conn, _ = _make_conn(
        fetchone_side_effect=[
            (
                [
                    {"user_id": 5, "tx_count": 8, "fraud_count": 3},
                ],
                [
                    {"merchant_name": "Amazon", "tx_count": 5, "fraud_count": 2},
                ],
                [
                    {"user_id": 5, "merchant_name": "Amazon", "cnt": 5, "fraud_cnt": 2},
                ],
            ),
        ]
    )

    with patch("services.db_service.get_conn", return_value=conn):
        from services.db_service import get_full_fraud_graph_from_log_current

        g = get_full_fraud_graph_from_log_current()

    # Same node shape
    user_node = next(n for n in g["nodes"] if n["type"] == "user")
    assert user_node["id"] == "u_5"
    assert user_node["fraud_rate"] == 3 / 8
    # Edges
    assert g["edges"][0]["from"] == "u_5"
    assert g["edges"][0]["to"].startswith("m_")
    assert g["edges"][0]["weight"] == 5


def test_log_current_graph_restricts_to_7_days():
    """The default `days=7` MUST be in the SQL params so the query doesn't
    scan rows older than 7 days. The user explicitly asked for this:
    'default itu 7 hari terakhir aja'."""
    conn, _ = _make_conn(
        fetchone_side_effect=[
            ([], [], []),
        ]
    )

    with patch("services.db_service.get_conn", return_value=conn):
        from services.db_service import get_full_fraud_graph_from_log_current

        get_full_fraud_graph_from_log_current()

    cur = conn.__enter__.return_value.cursor.return_value.__enter__.return_value
    params = cur.execute.call_args[0][1]
    # params order: (days, hour_min, hour_max, min_tx_count, user_limit,
    #                min_tx_count, merch_limit)
    assert params[0] == 7
    # Verify SQL contains NOW() - interval
    sql = cur.execute.call_args[0][0]
    assert "NOW()" in sql
    assert "interval" in sql
    assert "detected_at" in sql


def test_log_current_graph_clamps_days():
    """`days=0` and `days=9999` must be clamped — without this, a stray query
    string could OOM the DB."""
    conn, _ = _make_conn(fetchone_side_effect=[([], [], [])])

    with patch("services.db_service.get_conn", return_value=conn):
        from services.db_service import get_full_fraud_graph_from_log_current

        get_full_fraud_graph_from_log_current(days=0)

    cur = conn.__enter__.return_value.cursor.return_value.__enter__.return_value
    params = cur.execute.call_args[0][1]
    assert params[0] == 1  # clamped up from 0


def test_log_current_graph_clamps_hour_window():
    """Out-of-range hour values must be clamped to 0..23; an inverted window
    (min > max) is swapped so the SQL doesn't return empty by mistake."""
    conn, _ = _make_conn(fetchone_side_effect=[([], [], [])])

    with patch("services.db_service.get_conn", return_value=conn):
        from services.db_service import get_full_fraud_graph_from_log_current

        get_full_fraud_graph_from_log_current(hour_min=99, hour_max=-5)

    cur = conn.__enter__.return_value.cursor.return_value.__enter__.return_value
    params = cur.execute.call_args[0][1]
    # Clamp: hour_min=99→23, hour_max=-5→0, then swapped because 23>0
    # Final: params[1]=0 (hour_min after swap), params[2]=23 (hour_max)
    assert params[1] == 0
    assert params[2] == 23


# ── /fraud-graph route filter-source selection ────────────────────────────────


def test_route_default_uses_log_current_directly_skipping_memgraph():
    """When no filters are active, the route must SKIP Memgraph entirely and
    read from log_current. This is the critical latency fix — a slow/hung
    Memgraph container can no longer block the dashboard's first paint."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }

    log_graph = {"nodes": [{"id": "u_1", "type": "user"}], "edges": []}

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_db.get_full_fraud_graph_from_log_current.return_value = log_graph
        res = client.get("/api/stats/fraud-graph", cookies=cookies)

    assert res.status_code == 200
    # Memgraph must NOT be called in the default path — that's the point.
    mock_mg.get_full_fraud_graph.assert_not_called()
    mock_db.get_full_fraud_graph_from_log_current.assert_called_once()
    mock_db.get_full_fraud_graph_from_db.assert_not_called()


def test_route_active_filter_uses_transactions_not_log_current():
    """When min_fraud_rate > 0, the route must use the FULL `transactions`
    history (10M rows) so the filter has the largest sample — NOT the
    7-day log_current default view."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }

    full_graph = {"nodes": [{"id": "u_99", "type": "user"}], "edges": []}

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_full_fraud_graph.return_value = {"nodes": [], "edges": []}
        mock_db.get_full_fraud_graph_from_db.return_value = full_graph
        res = client.get(
            "/api/stats/fraud-graph?min_fraud_rate=0.3",
            cookies=cookies,
        )

    assert res.status_code == 200
    mock_db.get_full_fraud_graph_from_db.assert_called_once()
    mock_db.get_full_fraud_graph_from_log_current.assert_not_called()


def test_route_hour_window_uses_transactions():
    """`hour_min=12 hour_max=18` (narrowed from 0..23) is an active filter."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_full_fraud_graph.return_value = {"nodes": [], "edges": []}
        mock_db.get_full_fraud_graph_from_db.return_value = {
            "nodes": [{"id": "u_1", "type": "user"}],
            "edges": [],
        }
        res = client.get(
            "/api/stats/fraud-graph?hour_min=12&hour_max=18",
            cookies=cookies,
        )

    assert res.status_code == 200
    mock_db.get_full_fraud_graph_from_db.assert_called_once()
    mock_db.get_full_fraud_graph_from_log_current.assert_not_called()


def test_route_min_tx_count_filter_uses_transactions():
    """`min_tx_count=5` (above the default 1) is an active filter."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_full_fraud_graph.return_value = {"nodes": [], "edges": []}
        mock_db.get_full_fraud_graph_from_db.return_value = {
            "nodes": [{"id": "u_1", "type": "user"}],
            "edges": [],
        }
        res = client.get(
            "/api/stats/fraud-graph?min_tx_count=5",
            cookies=cookies,
        )

    assert res.status_code == 200
    mock_db.get_full_fraud_graph_from_db.assert_called_once()
    mock_db.get_full_fraud_graph_from_log_current.assert_not_called()


def test_route_prefers_memgraph_when_source_memgraph_and_has_data():
    """Explicit `source=memgraph` calls Memgraph. When Memgraph has nodes
    the result is returned as-is (no Postgres fallback)."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }

    mg_graph = {"nodes": [{"id": "u_1", "type": "user", "fraud_rate": 0.1}], "edges": []}

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_full_fraud_graph.return_value = mg_graph
        res = client.get("/api/stats/fraud-graph?source=memgraph", cookies=cookies)

    assert res.status_code == 200
    assert res.json() == mg_graph
    mock_mg.get_full_fraud_graph.assert_called_once()
    mock_db.get_full_fraud_graph_from_log_current.assert_not_called()
    mock_db.get_full_fraud_graph_from_db.assert_not_called()
