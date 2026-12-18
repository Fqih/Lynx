"""tests/test_user_graph_from_db.py — Postgres fallback for /graph/filter?type=user.

Bug repro: dashboard user-search filter (User ID input) calls
`/api/stats/graph/filter?type=user&user_id=X`. The backend uses Memgraph
via `memgraph_service.get_graph_for_user`, which returns empty nodes when
Memgraph is empty (fresh container). Fix: `db_service.get_user_graph_from_db`
builds the same {nodes, edges} shape from Postgres log_current + transactions.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch


def test_user_graph_user_node_and_merchants():
    """User 42: 10 hist + 5 demo transactions, 4 unique merchants total."""
    fake_cur = MagicMock()
    # Single CTE query returns 4 json_agg columns:
    # (user_stats, demo_stats, merchants, merch_rates)
    fake_cur.fetchone.return_value = (
        [{"total": 10, "fraud_count": 2}],  # user_stats: 10 hist tx, 2 fraud
        [{"total": 5, "fraud_count": 4}],  # demo_stats: 5 demo tx, 4 fraud
        [  # merchants (already sorted by total_tx DESC)
            {"merchant_name": "Amazon", "total_tx": 7, "fraud_tx": 3},
            {"merchant_name": "Netflix", "total_tx": 3, "fraud_tx": 0},
            {"merchant_name": "Uber", "total_tx": 2, "fraud_tx": 1},
            {"merchant_name": "Spotify", "total_tx": 3, "fraud_tx": 2},
        ],
        [
            {"merchant_name": "Amazon", "mfr": 5 / 100},
            {"merchant_name": "Netflix", "mfr": 1 / 50},
            {"merchant_name": "Uber", "mfr": 8 / 30},
            {"merchant_name": "Spotify", "mfr": 3 / 20},
        ],
    )
    fake_conn = MagicMock()
    fake_conn.__enter__.return_value.cursor.return_value.__enter__.return_value = fake_cur

    with patch("services.db_service.get_conn", return_value=fake_conn):
        from services.db_service import get_user_graph_from_db

        g = get_user_graph_from_db(user_id=42)

    # 1 user node + 4 merchant nodes
    assert len(g["nodes"]) == 5
    assert g["nodes"][0]["id"] == "u_42"
    assert g["nodes"][0]["type"] == "user"
    assert g["nodes"][0]["fraud_rate"] == 6 / 15  # 6 fraud / 15 total
    merch_ids = {n["id"] for n in g["nodes"][1:]}
    assert merch_ids == {"m_Amazon", "m_Netflix", "m_Uber", "m_Spotify"}
    # Edges: 4 (one per merchant)
    assert len(g["edges"]) == 4
    for e in g["edges"]:
        assert e["from"] == "u_42"
        assert e["to"].startswith("m_")
        assert e["weight"] > 0
    # Sorted by tx_count DESC: Amazon(7), then 3-tie broken alphabetically
    first_merch = g["nodes"][1]
    assert first_merch["id"] == "m_Amazon"
    assert first_merch["tx_count"] == 7


def test_user_graph_no_data_returns_center_node_only():
    """User 999 has no history → still shows the centre user node so the
    search UI gives feedback ('found user, no neighbors yet')."""
    fake_cur = MagicMock()
    # All 4 json_agg columns are empty (or wrap None)
    fake_cur.fetchone.return_value = (None, None, [], [])
    fake_conn = MagicMock()
    fake_conn.__enter__.return_value.cursor.return_value.__enter__.return_value = fake_cur

    with patch("services.db_service.get_conn", return_value=fake_conn):
        from services.db_service import get_user_graph_from_db

        g = get_user_graph_from_db(user_id=999)

    # Centre node only, no edges (no merchants)
    assert len(g["nodes"]) == 1
    assert g["nodes"][0]["id"] == "u_999"
    assert g["nodes"][0]["fraud_rate"] == 0.0
    assert g["edges"] == []


def test_user_graph_uses_single_cte():
    """get_user_graph_from_db must use a single CTE with json_agg so all 5
    sub-aggregates (user, demo, hist merch, demo merch, merch fraud rate)
    come back in ONE round trip. The previous version opened a separate
    cursor per aggregate — 5× the network + parse overhead on a 10M-row
    `transactions` table."""
    from services import db_service as svc
    import inspect

    src = inspect.getsource(svc.get_user_graph_from_db)
    # Single CTE block
    assert "WITH user_agg AS" in src
    assert "demo_agg AS" in src
    assert "hist_merch AS" in src
    assert "demo_merch AS" in src
    assert "merged AS" in src
    assert "merch_fraud_rate AS" in src
    # Single json_agg fan-out
    assert "json_agg(row_to_json" in src
    # Single connection (was 1 conn × 5 cursors = 5 cursors before)
    assert src.count("get_conn()") == 1
    # No more linear scan over hist_merch / demo_merch dicts
    assert "for mname, tx_count, fraud_count" not in src


def test_graph_filter_route_uses_postgres_directly_for_user():
    """`/api/stats/graph/filter?type=user&user_id=42` MUST go straight to
    Postgres — no Memgraph round-trip. The Detail Transaksi panel on the
    dashboard relies on this route, and serializing Memgraph-timeout-then-
    fallback would visibly block Riwayat User + Graf Transaksi from
    rendering on first paint.
    """
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }

    fake_pg = {
        "nodes": [
            {"id": "u_42", "label": "U_42", "type": "user", "fraud_rate": 0.1},
            {
                "id": "m_Amazon",
                "label": "Amazon",
                "type": "merchant",
                "fraud_rate": 0.05,
                "tx_count": 3,
                "fraud_count": 1,
            },
        ],
        "edges": [
            {
                "from": "u_42",
                "to": "m_Amazon",
                "weight": 3,
                "is_fraud": True,
            }
        ],
    }

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_db.get_user_graph_from_db.return_value = fake_pg
        res = client.get(
            "/api/stats/graph/filter?type=user&user_id=42",
            cookies=cookies,
        )

    assert res.status_code == 200
    body = res.json()
    assert body["nodes"][0]["id"] == "u_42"
    assert len(body["edges"]) == 1
    mock_db.get_user_graph_from_db.assert_called_once_with(42)
    # The whole point of the rewrite: Memgraph must NOT be touched.
    mock_mg.get_graph_for_user.assert_not_called()


def test_graph_filter_route_user_returns_empty_when_postgres_fails():
    """If the Postgres single-CTE path raises, the route returns an empty
    graph and tries Memgraph as a last-ditch fallback. (Useful when PG is
    down — Memgraph can still serve a degraded view.)"""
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
        mock_db.get_user_graph_from_db.side_effect = Exception("pg down")
        mock_mg.get_graph_for_user.return_value = {"nodes": [], "edges": []}
        res = client.get(
            "/api/stats/graph/filter?type=user&user_id=42",
            cookies=cookies,
        )

    assert res.status_code == 200
    assert res.json() == {"nodes": [], "edges": []}
    # Postgres was tried first and failed → Memgraph fallback invoked.
    mock_db.get_user_graph_from_db.assert_called_once_with(42)
    mock_mg.get_graph_for_user.assert_called_once_with(42)


def test_graph_filter_route_user_recovers_from_postgres_via_memgraph():
    """If Postgres fails AND Memgraph has data, return Memgraph's shape
    instead of empty — this is the last-ditch path that kept the previous
    fallback behaviour alive for total-PG-outage scenarios."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }

    fake_mg = {
        "nodes": [{"id": "u_42", "label": "U_42", "type": "user", "fraud_rate": 0.1}],
        "edges": [],
    }

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_db.get_user_graph_from_db.side_effect = Exception("pg down")
        mock_mg.get_graph_for_user.return_value = fake_mg
        res = client.get(
            "/api/stats/graph/filter?type=user&user_id=42",
            cookies=cookies,
        )

    assert res.status_code == 200
    assert res.json() == fake_mg


def test_fraud_graph_endpoint_accepts_hour_window():
    """`/fraud-graph` accepts hour_min / hour_max and forwards them."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }

    with patch("api.routes.stats.memgraph_service") as mock_mg:
        mock_mg.get_full_fraud_graph.return_value = {"nodes": [], "edges": []}
        res = client.get(
            "/api/stats/fraud-graph?hour_min=12&hour_max=18",
            cookies=cookies,
        )

    assert res.status_code == 200
    args, kwargs = mock_mg.get_full_fraud_graph.call_args
    assert kwargs["hour_min"] == 12
    assert kwargs["hour_max"] == 18


def test_fraud_graph_endpoint_clamps_hours():
    """hour_min=99 must clamp to 23; hour_max=-5 must clamp to 0."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }

    with patch("api.routes.stats.memgraph_service") as mock_mg:
        mock_mg.get_full_fraud_graph.return_value = {"nodes": [], "edges": []}
        client.get("/api/stats/fraud-graph?hour_min=99", cookies=cookies)
        args, kwargs = mock_mg.get_full_fraud_graph.call_args
        assert kwargs["hour_min"] == 23
        assert kwargs["hour_max"] == 23

        client.get("/api/stats/fraud-graph?hour_max=-5", cookies=cookies)
        args, kwargs = mock_mg.get_full_fraud_graph.call_args
        assert kwargs["hour_min"] == 0
        assert kwargs["hour_max"] == 0
