"""tests/test_memgraph_index_and_timeout.py — config + index creation on driver init.

Bug repro: After the user's 10M-row restore, every Memgraph query exceeded
the 3-second timeout, killing the driver on every request. The Memgraph
container itself was also running with corrupt WAL files — meaning the graph
was effectively empty after every container restart.

Fixes:
1. Bump default timeout to 10s (override via MEMGRAPH_QUERY_TIMEOUT_SEC env).
2. On first driver connect, create indexes on User(userId), Merchant(name),
   and the :TRANSACTION edge label so lookups don't full-scan.
3. Fix get_degree_centrality() Cypher: `t1` and `t2` were referenced after
   a WITH clause that took them out of scope → "Unbound variable: t1".
4. populate_from_postgres_if_empty() now reads from Postgres in batches and
   uses UNWIND to bulk-insert into Memgraph (was: row-by-row).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch


def test_default_timeout_is_10s_when_env_unset(monkeypatch):
    """Without MEMGRAPH_QUERY_TIMEOUT_SEC env var, default is 10s."""
    monkeypatch.delenv("MEMGRAPH_QUERY_TIMEOUT_SEC", raising=False)
    # Reimport the module fresh
    import importlib
    import services.memgraph_service as svc

    importlib.reload(svc)
    assert svc._QUERY_TIMEOUT_SEC == 10.0


def test_env_timeout_overrides_default(monkeypatch):
    """MEMGRAPH_QUERY_TIMEOUT_SEC=15.5 → service uses 15.5s."""
    monkeypatch.setenv("MEMGRAPH_QUERY_TIMEOUT_SEC", "15.5")
    import importlib
    import services.memgraph_service as svc

    importlib.reload(svc)
    assert svc._QUERY_TIMEOUT_SEC == 15.5


def test_get_driver_creates_indexes_on_first_connect(monkeypatch):
    """First connect to Memgraph must CREATE INDEX on User.userId,
    Merchant.name, and the :TRANSACTION edge."""
    import importlib
    import services.memgraph_service as svc

    importlib.reload(svc)
    # Reset module-level driver so the connection-init path runs
    svc._driver = None

    fake_driver = MagicMock()
    fake_session = MagicMock()
    fake_session.__enter__.return_value.run.return_value = []
    fake_driver.session.return_value = fake_session

    with (
        patch.object(svc, "GraphDatabase") as fake_gd,
        patch.object(svc, "_run_query_unbounded") as fake_unbounded,
    ):
        fake_gd.driver.return_value = fake_driver
        svc._get_driver()  # force init

    # 8 indexes: User.userId + User.fraud_rate + Merchant.name +
    # Merchant.fraud_rate + edge label + 3 edge property indexes
    # (TRANSACTION.hour, is_fraud, log_id).
    assert fake_unbounded.call_count == 8
    sqls = [c.args[0] for c in fake_unbounded.call_args_list]
    # Memgraph community does NOT support `IF NOT EXISTS` — verify we use
    # the bare CREATE INDEX / CREATE EDGE INDEX syntax.
    for s in sqls:
        assert "IF NOT EXISTS" not in s, f"Memgraph community parser rejects: {s}"
    assert any(s.startswith("CREATE INDEX") and ":User(userId)" in s for s in sqls)
    assert any(s.startswith("CREATE INDEX") and ":User(fraud_rate)" in s for s in sqls)
    assert any(s.startswith("CREATE INDEX") and ":Merchant(name)" in s for s in sqls)
    assert any(s.startswith("CREATE INDEX") and ":Merchant(fraud_rate)" in s for s in sqls)
    # Memgraph community rejects `CREATE EDGE INDEX ON :TRANSACTION;` (no
    # property list — that's an edge label index, enterprise-only). The
    # `label` index is therefore a property index on the edge.
    assert any(s.startswith("CREATE INDEX") and ":TRANSACTION(label)" in s for s in sqls)
    # Property indexes on TRANSACTION — these keep `WHERE t.hour >= ...`
    # queries from full-scanning every edge on a 10M-edge graph.
    assert any(s.startswith("CREATE INDEX") and ":TRANSACTION(hour)" in s for s in sqls)
    assert any(s.startswith("CREATE INDEX") and ":TRANSACTION(is_fraud)" in s for s in sqls)
    assert any(s.startswith("CREATE INDEX") and ":TRANSACTION(log_id)" in s for s in sqls)


def test_get_degree_centrality_cypher_syntax_is_valid():
    """The Cypher must not reference `t1` or `t2` after a WITH that takes them
    out of scope. Memgraph would otherwise throw `Unbound variable: t1`."""
    from services import memgraph_service
    import inspect

    src = inspect.getsource(memgraph_service.get_degree_centrality)
    # The bug: a second WITH clause referenced t1/t2 from the first WITH.
    # Our fix: aggregate in a single WITH. Verify both aggs are in the same WITH.
    assert "WITH u, m," in src
    # t1 and t2 should NOT appear outside the OPTIONAL MATCH clause
    after_opt_match = src.split("OPTIONAL MATCH")[1] if "OPTIONAL MATCH" in src else ""
    # There should be only ONE WITH clause after OPTIONAL MATCH (the fix).
    with_count = after_opt_match.split("WITH").__len__() - 1
    assert with_count == 1, f"expected single WITH after OPTIONAL MATCH, got {with_count}"


def test_populate_from_postgres_if_empty_uses_batched_unwind():
    """populate_from_postgres_if_empty must use UNWIND for batched inserts,
    not row-by-row."""
    from services import memgraph_service
    import inspect

    src = inspect.getsource(memgraph_service.populate_from_postgres_if_empty)
    assert "UNWIND" in src
    assert "batch_size" in src
    # Must have a fallback path for per-row errors
    assert "insert_new_transaction" in src


def test_populate_from_postgres_if_empty_has_max_rows_cap():
    """populate_from_postgres_if_empty must accept max_rows to bound the
    cold-start backfill (10M rows would take hours otherwise)."""
    from services import memgraph_service
    import inspect

    sig = inspect.signature(memgraph_service.populate_from_postgres_if_empty)
    assert "max_rows" in sig.parameters
    assert sig.parameters["max_rows"].default <= 1_000_000
    # The Cypher must NOT do a Cartesian product (caused 10M² row writes
    # before the fix).
    src = inspect.getsource(memgraph_service.populate_from_postgres_if_empty)
    assert "range(0, size($user_ids)-1)" in src
    cross_join = "UNWIND $user_ids AS uid\nUNWIND $merch_names AS mname"
    assert cross_join not in src


def test_lifespan_memgraph_init_is_async_background():
    """main.py lifespan must not block on Memgraph backfill — should kick
    off the heavy work in a background task so the HTTP server comes up
    fast even when the graph is empty."""
    import main

    src = __import__("inspect").getsource(main.lifespan)
    # Background task pattern
    assert "asyncio.create_task" in src
    assert "_memgraph_init_background" in src
    # Timeout on the warm-up so a stuck Memgraph doesn't deadlock boot
    assert "asyncio.wait_for" in src
    # Driver warm-up is fire-and-forget, not awaited
    assert "Ready." in src  # boot completes BEFORE backfill finishes
