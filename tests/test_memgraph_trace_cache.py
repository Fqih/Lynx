"""tests/test_memgraph_trace_cache.py — TTL cache for slow Memgraph trace queries.

The user's pain point: VPS-side Memgraph (10M+ nodes/edges) makes
`trace_user_memgraph`, `get_bfs_neighbors`, and `get_degree_centrality`
bust the 10s wall-clock timeout. With 4 inference pipelines running in
parallel on each row click + the dashboard's auto-refresh timers, every
page load hit the timeout.

Fix: in-memory TTL cache (default 120s) keyed by
`(function_name, user_id, merchant_or_depth)`. Errors are NOT cached —
the next call should retry rather than pin a transient failure.

Cache invalidation: `insert_new_transaction` busts the cache for the
submitting user so the BG inference pipeline that runs ~10s after submit
sees the freshly-added edge instead of a 120s-old summary.

These tests cover:
  1. cache hit returns the stored string without re-querying Memgraph
  2. cache miss runs the Cypher exactly once and stores the result
  3. TTL expiry causes the next call to re-run the query
  4. distinct keys (different user / different merchant / different
     depth) are stored independently
  5. errors during query execution are NOT cached
  6. `clear_trace_cache()` drops everything; `invalidate_trace_cache_for_user`
     drops only keys for that user
  7. `insert_new_transaction` invalidates the cache for that user
     (so the inference pipeline sees the new edge)
"""

from __future__ import annotations

from unittest.mock import patch

import time as _time


# ── 1. Cache hit short-circuits Memgraph ─────────────────────────────────────


def test_trace_user_memgraph_cache_hit_skips_query():
    """When the result is cached, the wrapped function must NOT call
    `_run_query` — the whole point of the cache is to avoid hitting
    Memgraph on repeat inference calls."""
    import services.memgraph_service as svc

    svc.clear_trace_cache()
    svc._trace_cache_set(("trace_user_memgraph", 42, None), "CACHED_RESULT", ttl=120)

    # Force-call with a MagicMock _run_query — if the cache is honored,
    # it never gets called.
    with patch.object(svc, "_run_query") as mock_query:
        out = svc.trace_user_memgraph(42)

    assert out == "CACHED_RESULT", f"got: {out!r}"
    mock_query.assert_not_called()
    svc.clear_trace_cache()


# ── 2. Cache miss queries Memgraph and stores the result ───────────────────


def test_trace_user_memgraph_cache_miss_runs_query_and_stores():
    """First call (cache miss) hits Memgraph, then the next call hits
    the cache. The cached value must equal what Cypher returned."""
    import services.memgraph_service as svc

    svc.clear_trace_cache()
    fake_rows = [
        {"t": {"hour": 3, "amount": 50}, "merchant": "Amazon"},
        {"t": {"hour": 14, "amount": 20}, "merchant": "Netflix"},
    ]

    with patch.object(svc, "_run_query", return_value=fake_rows) as mock_query:
        first = svc.trace_user_memgraph(7)
        # Second call should be a cache hit — _run_query count stays at 1.
        with patch.object(svc, "_run_query") as m2:
            second = svc.trace_user_memgraph(7)
            m2.assert_not_called()

    assert first == second, "cache hit must return identical result"
    assert "Amazon" in first and "Netflix" in first
    assert mock_query.call_count == 1
    # Stats should show exactly one entry now (with TTL >= 119s remaining)
    stats = svc._trace_cache_stats()
    assert stats["size"] == 1
    assert stats["newest_ttl_remaining"] >= 119.0
    svc.clear_trace_cache()


# ── 3. TTL expiry causes re-query on next call ──────────────────────────────


def test_ttl_expiry_re_runs_query(monkeypatch):
    """Setting a near-zero TTL means the very next call must hit
    Memgraph again. The `monkeypatch` on the internal ttl default makes
    the test deterministic."""
    import services.memgraph_service as svc

    svc.clear_trace_cache()
    # Stuff a fresh entry that will expire almost immediately.
    svc._trace_cache_set(
        ("trace_user_memgraph", 99, None),
        "STALE",
        ttl=0.05,  # 50ms
    )

    with patch.object(svc, "_run_query", return_value=[]) as mock_query:
        # Sleep enough that the entry has expired.
        _time.sleep(0.1)
        out = svc.trace_user_memgraph(99)

    assert out != "STALE"
    mock_query.assert_called_once()
    svc.clear_trace_cache()


# ── 4. Key isolation: different (uid, merchant, depth) → different entries ──


def test_distinct_keys_are_stored_independently():
    """Two different callers must not share a cache entry even if their
    function name is the same. This is the `degree_centrality(user, merch)`
    cross-contamination bug that motivated keyed-on-(uid,merch)."""
    import services.memgraph_service as svc

    svc.clear_trace_cache()
    with patch.object(svc, "_run_query", return_value=[]) as m:
        svc.get_degree_centrality(1, "Amazon")
        svc.get_degree_centrality(2, "Amazon")
        svc.get_degree_centrality(1, "Netflix")
        svc.get_bfs_neighbors(1, depth=2)
        svc.get_bfs_neighbors(1, depth=3)

    # 3 user-merch combos for degree + 2 depth variants for BFS = 5
    assert svc._trace_cache_stats()["size"] == 5
    # The query ran once per unique key
    assert m.call_count == 5
    svc.clear_trace_cache()


# ── 5. Errors during query are NOT cached ────────────────────────────────────


def test_query_exception_is_not_cached():
    """If the Cypher raises (Memgraph down, timeout, syntax error), the
    next call must try again — pinning a "[Memgraph unavailable]" string
    for 2 minutes would silently degrade the inference pipeline."""
    import services.memgraph_service as svc

    svc.clear_trace_cache()

    # First call: _run_query raises → cache stays empty, function returns
    # the fail-soft error string to the caller.
    with patch.object(svc, "_run_query", side_effect=RuntimeError("mg down")):
        out = svc.trace_user_memgraph(123)
    assert out == "[Memgraph unavailable]"
    assert svc._trace_cache_stats()["size"] == 0, "errors must not poison the cache"

    # Second call: same key, _run_query now succeeds → result IS cached.
    with patch.object(svc, "_run_query", return_value=[]):
        a = svc.trace_user_memgraph(123)
    assert svc._trace_cache_stats()["size"] == 1
    svc.clear_trace_cache()


# ── 6. clear_trace_cache + invalidate_trace_cache_for_user ──────────────────


def test_clear_trace_cache_drops_all():
    """`clear_trace_cache()` is the admin "force a fresh graph" switch;
    it must drop every cached entry regardless of key."""
    import services.memgraph_service as svc

    svc._trace_cache_set(("trace_user_memgraph", 1, None), "a", ttl=120)
    svc._trace_cache_set(("trace_user_memgraph", 2, None), "b", ttl=120)
    svc._trace_cache_set(("get_bfs_neighbors", 1, 2), "c", ttl=120)
    assert svc._trace_cache_stats()["size"] == 3
    n = svc.clear_trace_cache()
    assert n == 3
    assert svc._trace_cache_stats()["size"] == 0


def test_invalidate_trace_cache_for_user_only_drops_matching_keys():
    """`invalidate_trace_cache_for_user` MUST only drop entries whose key
    contains the given user_id — other users' caches are still warm.
    The key is (function_name, user_id, depth_or_merchant), so we match
    against index 1."""
    import services.memgraph_service as svc

    svc.clear_trace_cache()
    svc._trace_cache_set(("trace_user_memgraph", 1, None), "u1-trace", ttl=120)
    svc._trace_cache_set(("trace_user_memgraph", 2, None), "u2-trace", ttl=120)
    svc._trace_cache_set(("get_bfs_neighbors", 1, 2), "u1-bfs", ttl=120)
    svc._trace_cache_set(("get_bfs_neighbors", 2, 2), "u2-bfs", ttl=120)
    svc._trace_cache_set(("get_degree_centrality", 1, "Amazon"), "u1-dc", ttl=120)

    n = svc.invalidate_trace_cache_for_user(1)
    assert n == 3, f"user 1 should drop 3 entries, got {n}"
    remaining = [k for k in svc._trace_cache]
    assert len(remaining) == 2
    for k in remaining:
        assert k[1] == 2, f"stale entry for user 1 still present: {k}"
    svc.clear_trace_cache()


# ── 7. insert_new_transaction busts the cache for that user ────────────────


def test_insert_new_transaction_invalidates_cache_for_user():
    """Submitting a new transaction must drop cached traces for that
    user_id — otherwise the BG inference pipeline ~10s after submit
    would LLM-explain a stale 120s-old graph summary that pre-dates
    the brand-new edge.

    We patch `_run_query` (inside `insert_new_transaction`) so we can
    verify the Cypher ran without needing a live Memgraph, and check
    that the cache key was dropped as a side-effect."""
    import services.memgraph_service as svc

    svc.clear_trace_cache()
    svc._trace_cache_set(("trace_user_memgraph", 42, None), "OLD", ttl=120)

    # _run_query returns a list of records shape — only matters that it
    # doesn't raise. The function will call _run_query once for the MERGE,
    # then invalidate the cache.
    with patch.object(svc, "_run_query", return_value=[]):
        ok = svc.insert_new_transaction(
            {
                "user_id": 42,
                "merchant_name": "Amazon",
                "amount": 10.0,
                "hour": 14,
                "mcc": "5411",
                "is_online": False,
                "is_fraud": False,
            }
        )

    assert ok is True
    # The OLD entry for user 42 must be gone. A different user's entry
    # must be untouched.
    svc._trace_cache_set(("trace_user_memgraph", 99, None), "OTHER", ttl=120)
    # Re-stuff user 42 to make the negative assertion clean.
    svc._trace_cache_set(("trace_user_memgraph", 42, None), "RE-STUFFED", ttl=120)
    with patch.object(svc, "_run_query", return_value=[]):
        svc.insert_new_transaction(
            {
                "user_id": 42,
                "merchant_name": "Netflix",
                "amount": 5.0,
                "hour": 9,
                "mcc": "4899",
                "is_online": True,
                "is_fraud": False,
            }
        )
    # User 99 still has its cache; user 42 doesn't.
    assert svc._trace_cache_get(("trace_user_memgraph", 99, None)) == "OTHER"
    assert svc._trace_cache_get(("trace_user_memgraph", 42, None)) is None
    svc.clear_trace_cache()


def test_insert_new_transaction_failure_does_not_break_submitter():
    """If Memgraph raises during the MERGE (network blip, container
    restart mid-submit), insert_new_transaction must return False and
    never crash the route. The cache invalidation only runs on the
    success path, so an older stale entry is fine here."""
    import services.memgraph_service as svc

    svc.clear_trace_cache()
    svc._trace_cache_set(("trace_user_memgraph", 7, None), "PRE-EXISTING", ttl=120)

    with patch.object(svc, "_run_query", side_effect=RuntimeError("conn refused")):
        ok = svc.insert_new_transaction(
            {
                "user_id": 7,
                "merchant_name": "Amazon",
                "amount": 1.0,
                "hour": 12,
                "mcc": "5411",
                "is_online": False,
                "is_fraud": False,
            }
        )

    assert ok is False
    # On failure path we deliberately don't invalidate — the route would
    # log the failure and the user can retry. Cache size unchanged.
    assert svc._trace_cache_stats()["size"] == 1
    svc.clear_trace_cache()
