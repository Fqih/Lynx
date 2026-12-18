"""tests/test_memgraph_top_users_tx_count.py — tx_count edge-counting for top users/merchants.

Bug: `get_top_users()` and `get_top_merchants()` (in memgraph_service.py)
originally used `COALESCE(u.total_transactions, 0)` for tx_count. The
`total_transactions` property is never set on User/Merchant nodes anywhere
in the codebase — so every user/merchant appeared with `tx_count: 0`
even though they had edges. Dashboard showed "0 transaksi total" for
every entry.

Fix: count from actual TRANSACTION edges. The new Cypher traverses
[u:User]-[:TRANSACTION]->(), counts edges, and returns the count as
tx_count. Same for merchants.

These tests guard the Cypher shape via the `_run_query` kwarg check.
"""

from __future__ import annotations

from unittest.mock import patch


def test_get_top_users_uses_edge_count_not_stored_field():
    """The Memgraph get_top_users query must compute tx_count from edges,
    NOT from `u.total_transactions` (which is never set anywhere)."""
    from services import memgraph_service

    fake_rows = [
        {"user_id": 30, "fraud_rate": 0.008, "tx_count": 5},
        {"user_id": 42, "fraud_rate": 0.50, "tx_count": 12},
    ]

    with patch.object(memgraph_service, "_run_query", return_value=fake_rows) as fake_run:
        out = memgraph_service.get_top_users(limit=10)

    cypher = fake_run.call_args.args[0]
    kw = fake_run.call_args.kwargs

    # The Cypher must traverse edges to count transactions
    assert "MATCH (u:User)-[t:TRANSACTION]->()" in cypher, (
        "tx_count must be computed from edges (count(t)) — "
        "the old `COALESCE(u.total_transactions, 0)` returned 0 for every "
        "node because the property is never set."
    )
    assert "count(t)" in cypher, "edge-count must be aggregated via count(t)"
    assert "total_transactions" not in cypher, (
        "Regression: `total_transactions` is the broken field — the fix removes it from the query."
    )

    # The Python wrapper preserves the tx_count from the Cypher result
    assert out == [
        {"user_id": 30, "fraud_rate": 0.008, "tx_count": 5},
        {"user_id": 42, "fraud_rate": 0.50, "tx_count": 12},
    ]
    assert kw["limit"] == 10


def test_get_top_merchants_uses_edge_count_not_stored_field():
    """Same fix as get_top_users, but for Merchant nodes."""
    from services import memgraph_service

    fake_rows = [
        {"merchant_name": "merchant_140241801", "fraud_rate": 0.0, "tx_count": 3},
        {"merchant_name": "merchant_999", "fraud_rate": 0.25, "tx_count": 8},
    ]

    with patch.object(memgraph_service, "_run_query", return_value=fake_rows) as fake_run:
        out = memgraph_service.get_top_merchants(limit=10)

    cypher = fake_run.call_args.args[0]

    # Caller-side edges (the merchant can be the target of many transactions)
    assert "MATCH (m:Merchant)<-[t:TRANSACTION]-()" in cypher
    assert "count(t)" in cypher
    assert "total_transactions" not in cypher

    assert out == [
        {"merchant_name": "merchant_140241801", "fraud_rate": 0.0, "tx_count": 3},
        {"merchant_name": "merchant_999", "fraud_rate": 0.25, "tx_count": 8},
    ]


def test_get_top_users_returns_empty_on_query_failure():
    """If Memgraph is down/the query fails, return [] (UI shows 'Tidak ada data')."""
    from services import memgraph_service

    with patch.object(memgraph_service, "_run_query", side_effect=RuntimeError("driver dead")):
        out = memgraph_service.get_top_users(limit=10)

    assert out == []


def test_get_top_users_excludes_users_with_no_edges():
    """The new Cypher's `MATCH (u:User)-[t:TRANSACTION]->()` requires at
    least one edge. Users with fraud_rate but no edges (a degenerate state
    that shouldn't happen after the autosync fix, but could briefly after
    a wipe) are excluded. This is the correct behavior — a user with no
    transactions shouldn't appear in 'Top Users paling fraud'."""
    from services import memgraph_service

    # Memgraph returns only users with edges (the WHERE fraud_rate > 0
    # + edge traversal). The Python wrapper just passes through.
    fake_rows = [
        {"user_id": 30, "fraud_rate": 0.008, "tx_count": 5},
    ]
    with patch.object(memgraph_service, "_run_query", return_value=fake_rows):
        out = memgraph_service.get_top_users(limit=10)

    assert len(out) == 1
    assert out[0]["user_id"] == 30
    assert out[0]["tx_count"] == 5  # not 0


def test_get_top_users_filters_out_zero_and_null_fraud_rate_in_cypher():
    """The Cypher must filter `fraud_rate > 0` — otherwise users with
    fraud_rate=0 (the default if it was never set) would crowd out the
    actually-fraudulent users in the LIMIT 10 results."""
    from services import memgraph_service

    with patch.object(memgraph_service, "_run_query", return_value=[]) as fake_run:
        memgraph_service.get_top_users(limit=10)

    cypher = fake_run.call_args.args[0]
    assert "fraud_rate IS NOT NULL" in cypher
    assert "fraud_rate > 0" in cypher
