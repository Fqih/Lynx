"""tests/test_memgraph_merchant_neighbors_cache.py — TTL cache + server-side LIMIT for get_merchant_neighbors_batch.

Bug: Top Merchants panel hung on "Memuat..." for tens of seconds while the
dashboard was otherwise idle. Root cause was in
`services.memgraph_service.get_merchant_neighbors_batch`:

  1. **No TTL cache.** Other slow Memgraph trace helpers (`trace_user_memgraph`,
     `get_bfs_neighbors`, `get_degree_centrality`) go through
     `_trace_cache_get/_set` with a 60s TTL. The merchant batch path did
     not — every dashboard refresh hit Memgraph with the slow query.
  2. **`collect({...})` materialized ALL users per merchant** (potentially
     thousands) and the Python wrapper sliced to `limit` AFTER. On a 10M
     edge graph this dominated the wall-clock time of the panel.

Fix:
  - Add `_neighbors_batch_cache` (60s TTL) keyed on `(sorted_names, limit)`.
  - Use Memgraph's `collect(...)[..$cap]` server-side slice with
    `cap = limit * 4` headroom for ties; the Python wrapper still slices
    to `limit` defensively.

These tests guard both behaviors via the `_run_query` mock.
"""

from __future__ import annotations

import time
from unittest.mock import patch


def _clear_cache():
    """Reset the module-level cache between tests so TTL state doesn't leak."""
    from services import memgraph_service

    memgraph_service._neighbors_batch_cache.clear()


def test_merchant_neighbors_batch_uses_ttl_cache():
    """Second call with the same merchant names within 60s must NOT hit Memgraph."""
    from services import memgraph_service

    _clear_cache()

    fake_rows = [
        {"merchant_name": "M1", "user_id": 1, "fraud_rate": 0.1, "cnt": 5},
        {"merchant_name": "M1", "user_id": 2, "fraud_rate": 0.2, "cnt": 3},
    ]

    with patch.object(memgraph_service, "_run_query", return_value=fake_rows) as fake_run:
        out1 = memgraph_service.get_merchant_neighbors_batch(["M1", "M2"], limit=5)
        out2 = memgraph_service.get_merchant_neighbors_batch(
            ["M2", "M1"], limit=5
        )  # same set, reordered

    # Only ONE query — second call hits the cache.
    assert fake_run.call_count == 1, (
        f"expected cache hit on second call, got {fake_run.call_count} queries"
    )
    assert out1 == out2
    # Cache key sorts the names, so reordering must produce the same key.
    assert fake_run.call_args.kwargs["merchant_names"] == ["M1", "M2"]


def test_merchant_neighbors_batch_cache_key_includes_limit():
    """Same names + different limit → different cache key → 2 queries."""
    from services import memgraph_service

    _clear_cache()

    fake_rows = [
        {"merchant_name": "M1", "user_id": 1, "fraud_rate": 0.1, "cnt": 5},
    ]

    with patch.object(memgraph_service, "_run_query", return_value=fake_rows) as fake_run:
        memgraph_service.get_merchant_neighbors_batch(["M1"], limit=5)
        memgraph_service.get_merchant_neighbors_batch(["M1"], limit=10)

    assert fake_run.call_count == 2, "limit must participate in the cache key"


def test_merchant_neighbors_batch_cache_expires_after_ttl():
    """After TTL elapses, the next call must hit Memgraph again."""
    from services import memgraph_service

    _clear_cache()

    fake_rows = [{"merchant_name": "M1", "user_id": 1, "fraud_rate": 0.1, "cnt": 5}]

    # Force the first entry to be older than the TTL.
    old_time = time.monotonic() - (memgraph_service._NEIGHBORS_BATCH_TTL_SEC + 5)
    memgraph_service._neighbors_batch_cache[(("M1",), 5)] = (fake_rows, old_time)

    with patch.object(memgraph_service, "_run_query", return_value=fake_rows) as fake_run:
        memgraph_service.get_merchant_neighbors_batch(["M1"], limit=5)

    assert fake_run.call_count == 1, "expired cache entry must trigger a fresh query"


def test_merchant_neighbors_batch_uses_server_side_limit():
    """The Cypher must use `collect(...)[..$cap]` server-side slice.
    The original bug: `collect({...})` returned ALL users per merchant
    and the Python wrapper sliced afterwards — wasteful on big graphs."""
    from services import memgraph_service

    _clear_cache()

    fake_rows = [
        {"merchant_name": "M1", "user_id": 1, "fraud_rate": 0.1, "cnt": 5},
    ]

    with patch.object(memgraph_service, "_run_query", return_value=fake_rows) as fake_run:
        memgraph_service.get_merchant_neighbors_batch(["M1"], limit=5)

    cypher = fake_run.call_args.args[0]
    kw = fake_run.call_args.kwargs

    # The collect() must be sliced server-side via Memgraph's [..N] syntax.
    assert "collect(" in cypher and "[..$cap]" in cypher, (
        "regression: collect() must be sliced server-side. The original "
        "Cypher had `collect({...}) AS all_users` with no LIMIT — Memgraph "
        "materialized every user per merchant before the Python wrapper "
        "sliced to 5."
    )
    # The slice cap must be `limit * 4` headroom for ties.
    assert kw["cap"] == 20, f"cap should be limit*4 (5*4=20), got {kw['cap']}"


def test_merchant_neighbors_batch_empty_input_returns_empty_without_query():
    """Empty merchant_names → no SQL, no cache write."""
    from services import memgraph_service

    _clear_cache()

    with patch.object(memgraph_service, "_run_query") as fake_run:
        out = memgraph_service.get_merchant_neighbors_batch([], limit=5)

    assert out == []
    assert fake_run.call_count == 0
    assert memgraph_service._neighbors_batch_cache == {}


def test_merchant_neighbors_batch_failure_returns_empty_and_does_not_cache():
    """If Memgraph raises, return [] — and do NOT poison the cache with a
    partial/error result. The next call must try Memgraph again."""
    from services import memgraph_service

    _clear_cache()

    with patch.object(
        memgraph_service, "_run_query", side_effect=RuntimeError("driver dead")
    ) as fake_run:
        out = memgraph_service.get_merchant_neighbors_batch(["M1"], limit=5)

    assert out == []
    assert fake_run.call_count == 1
    # The cache must not hold the failed result.
    assert (("M1",), 5) not in memgraph_service._neighbors_batch_cache

    # A subsequent call must re-attempt the query (no stale negative cache).
    with patch.object(memgraph_service, "_run_query", return_value=[]) as fake_run2:
        memgraph_service.get_merchant_neighbors_batch(["M1"], limit=5)

    assert fake_run2.call_count == 1, (
        "a failure must NOT be cached as a negative result — "
        "the next call should re-attempt the query"
    )


def test_merchant_neighbors_batch_result_shape():
    """The Python wrapper must return rows shaped like
    {merchant_name, user_id, fraud_rate, count}."""
    from services import memgraph_service

    _clear_cache()

    fake_rows = [
        {"merchant_name": "M1", "user_id": 100, "fraud_rate": 0.25, "cnt": 7},
        {"merchant_name": "M1", "user_id": 101, "fraud_rate": 0.0, "cnt": 2},
    ]

    with patch.object(memgraph_service, "_run_query", return_value=fake_rows):
        out = memgraph_service.get_merchant_neighbors_batch(["M1"], limit=5)

    assert out == [
        {"merchant_name": "M1", "user_id": 100, "fraud_rate": 0.25, "count": 7},
        {"merchant_name": "M1", "user_id": 101, "fraud_rate": 0.0, "count": 2},
    ]


def test_merchant_neighbors_batch_handles_null_fraud_rate():
    """Memgraph can return `u.fraud_rate` as None for nodes that were
    MERGEd without the property set; the wrapper coerces to 0.0."""
    from services import memgraph_service

    _clear_cache()

    fake_rows = [
        {"merchant_name": "M1", "user_id": 100, "fraud_rate": None, "cnt": 5},
    ]

    with patch.object(memgraph_service, "_run_query", return_value=fake_rows):
        out = memgraph_service.get_merchant_neighbors_batch(["M1"], limit=5)

    assert out[0]["fraud_rate"] == 0.0
    assert out[0]["count"] == 5
