"""tests/test_stats_fallbacks.py — Postgres fallbacks for /user-summary and /merchant-summary.

Bug repro: After Memgraph restart (which wipes the graph since the on-disk
WAL is corrupted), /api/stats/user-summary and /api/stats/merchant-summary
return empty lists → dashboard shows "Tidak ada data" even though the user
restored 10M rows to Postgres log_current + transactions.

Fix: when Memgraph returns empty/throws, fall back to db_service queries
against the transactions table.
"""

from __future__ import annotations

from unittest.mock import patch


def _auth(client):
    return {
        "lynx_token": client.post(
            "/api/auth/login",
            json={"username": "demo", "password": "demo-pass"},
        ).cookies["lynx_token"]
    }


def test_user_summary_falls_back_when_memgraph_empty():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _auth(client)

    fake_db_users = [
        {"user_id": 1, "fraud_rate": 0.5, "tx_count": 10, "fraud_count": 5},
        {"user_id": 2, "fraud_rate": 0.3, "tx_count": 8, "fraud_count": 2},
    ]

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_top_users_cached.return_value = []
        mock_db.get_top_users_from_db.return_value = fake_db_users
        mock_db.get_user_neighbors_from_db_summary.return_value = []
        res = client.get("/api/stats/user-summary?limit=10", cookies=cookies)

    assert res.status_code == 200
    body = res.json()
    assert len(body) == 2
    assert body[0]["user_id"] == 1
    assert body[0]["fraud_rate"] == 0.5
    mock_db.get_top_users_from_db.assert_called_once()


def test_user_summary_prefers_memgraph_when_available():
    """If Memgraph has data, DO NOT call Postgres fallback."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _auth(client)

    fake_mg_users = [
        {"user_id": 1, "fraud_rate": 0.5, "tx_count": 10, "fraud_count": 5},
    ]

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_top_users_cached.return_value = fake_mg_users
        mock_mg.get_user_neighbors_batch.return_value = []
        res = client.get("/api/stats/user-summary?limit=10", cookies=cookies)

    assert res.status_code == 200
    body = res.json()
    assert len(body) == 1
    assert body[0]["user_id"] == 1
    mock_db.get_top_users_from_db.assert_not_called()


def test_merchant_summary_falls_back_when_memgraph_empty():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _auth(client)

    fake_db_merchants = [
        {"merchant_name": "Amazon", "fraud_rate": 0.4, "tx_count": 100, "fraud_count": 40},
        {"merchant_name": "Netflix", "fraud_rate": 0.2, "tx_count": 50, "fraud_count": 10},
    ]

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_top_merchants_cached.return_value = []
        mock_db.get_top_merchants_from_db.return_value = fake_db_merchants
        mock_db.get_merchant_neighbors_from_db_summary.return_value = []
        res = client.get("/api/stats/merchant-summary?limit=10", cookies=cookies)

    assert res.status_code == 200
    body = res.json()
    assert len(body) == 2
    assert body[0]["merchant_name"] == "Amazon"
    assert body[0]["fraud_rate"] == 0.4
    mock_db.get_top_merchants_from_db.assert_called_once()


def test_fraud_graph_falls_back_when_memgraph_empty():
    """Memgraph empty → route falls back to Postgres. With no filters active
    the default view reads from `log_current` (fast); with a filter active
    it reads from `transactions` (full history)."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _auth(client)

    fake_db_graph = {
        "nodes": [
            {"id": "u_1", "label": "U_1", "type": "user", "fraud_rate": 0.5},
            {"id": "m_Amazon", "label": "Amazon", "type": "merchant", "fraud_rate": 0.4},
        ],
        "edges": [
            {
                "from": "u_1",
                "to": "m_Amazon",
                "weight": 5,
                "is_fraud": True,
            }
        ],
    }

    # Default view: log_current is the source.
    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_full_fraud_graph.return_value = {"nodes": [], "edges": []}
        mock_db.get_full_fraud_graph_from_log_current.return_value = fake_db_graph
        res = client.get("/api/stats/fraud-graph", cookies=cookies)

    assert res.status_code == 200
    body = res.json()
    assert len(body["nodes"]) == 2
    assert body["nodes"][0]["id"] == "u_1"
    mock_db.get_full_fraud_graph_from_log_current.assert_called_once()
    mock_db.get_full_fraud_graph_from_db.assert_not_called()

    # Filtered view (min_fraud_rate=0.3): transactions is the source.
    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_full_fraud_graph.return_value = {"nodes": [], "edges": []}
        mock_db.get_full_fraud_graph_from_db.return_value = fake_db_graph
        res = client.get(
            "/api/stats/fraud-graph?min_fraud_rate=0.3",
            cookies=cookies,
        )

    assert res.status_code == 200
    mock_db.get_full_fraud_graph_from_db.assert_called_once()
    mock_db.get_full_fraud_graph_from_log_current.assert_not_called()


def test_fraud_graph_prefers_memgraph_when_data_exists():
    """`source=memgraph` is the explicit opt-in to use Memgraph. When Memgraph
    has nodes, the route returns them directly. The default path no longer
    touches Memgraph — that was the latency fix."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _auth(client)

    fake_mg_graph = {
        "nodes": [{"id": "u_1", "label": "U_1", "type": "user", "fraud_rate": 0.5}],
        "edges": [],
    }

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_full_fraud_graph.return_value = fake_mg_graph
        res = client.get(
            "/api/stats/fraud-graph?source=memgraph",
            cookies=cookies,
        )

    assert res.status_code == 200
    assert res.json() == fake_mg_graph
    mock_db.get_full_fraud_graph_from_db.assert_not_called()


def test_user_summary_handles_memgraph_exception():
    """If Memgraph throws (not just empty), still fall back to Postgres."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    cookies = _auth(client)

    with (
        patch("api.routes.stats.memgraph_service") as mock_mg,
        patch("api.routes.stats.db_service") as mock_db,
    ):
        mock_mg.get_top_users_cached.side_effect = Exception("memgraph dead")
        mock_db.get_top_users_from_db.return_value = [
            {"user_id": 99, "fraud_rate": 0.1, "tx_count": 5, "fraud_count": 1},
        ]
        mock_db.get_user_neighbors_from_db_summary.return_value = []
        res = client.get("/api/stats/user-summary?limit=10", cookies=cookies)

    assert res.status_code == 200
    body = res.json()
    assert len(body) == 1
    assert body[0]["user_id"] == 99
