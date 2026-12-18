"""api/routes/admin.py — Operator endpoints for the Memgraph / log_current sync.

These are gated by the same auth cookie as the rest of the API. Today both
endpoints are reachable by any authenticated user; tighten to admin-only if
you expose them beyond your own LAN.

Endpoints:
  POST /api/admin/wipe-log-current       → TRUNCATE log_current
  POST /api/admin/sync-from-memgraph     → rebuild log_current from Memgraph
  POST /api/admin/sync-to-memgraph       → rebuild Memgraph from log_current
  GET  /api/admin/sync-status            → counts on both sides + last action
  GET  /api/admin/memgraph-index-check   → probe each DDL index by name
                                            (existence + replay-parse result)
  GET  /api/admin/trace-cache            → inspect the per-user trace cache
  POST /api/admin/trace-cache/clear      → drop everything (force-reindex)

The architectural direction: Memgraph is the source of truth, log_current
is a mirror that lets dashboard panels render even when Memgraph is down.
The two endpoints above let the operator rotate either side without
restarting the API.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from services import db_service, memgraph_service

router = APIRouter(prefix="/admin", tags=["admin"])


def _require_auth(request: Request) -> dict:
    """Same JWT cookie check as the rest of the API. Local helper because
    the auth module doesn't export this symbol (each route file keeps its
    own copy — DRY violation, but the convention)."""
    from api.routes.auth import COOKIE_NAME, SECRET_KEY, ALGORITHM
    from jose import jwt, JWTError

    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")


@router.post("/wipe-log-current")
def wipe_log_current(request: Request):
    """Truncate log_current. Use this when Memgraph is the new source of
    truth and you want log_current to mirror it cleanly via
    `/sync-from-memgraph`.

    Side effect: dashboard "Riwayat User" + "Graf Transaksi" will be empty
    immediately after the call returns. The caller is expected to follow
    up with `/sync-from-memgraph` to refill it.
    """
    _require_auth(request)
    deleted = db_service.truncate_log_current()
    return {
        "ok": True,
        "deleted_rows": deleted,
        "next_step": "POST /api/admin/sync-from-memgraph",
    }


@router.post("/sync-from-memgraph")
def sync_from_memgraph(request: Request, max_rows: int = 100_000):
    """Rebuild log_current from Memgraph TRANSACTION edges.

    Pulls each edge from Memgraph and INSERTs a matching row into
    log_current (with derived columns derived from the edge properties).
    Skips rows whose log_id already exists, so it's safe to run more than
    once. Capped at `max_rows` (default 100k) — call repeatedly to drain a
    larger graph.
    """
    _require_auth(request)
    max_rows = max(1, min(1_000_000, int(max_rows)))
    written = memgraph_service.rebuild_log_current_from_memgraph(
        max_rows=max_rows,
    )
    return {
        "ok": True,
        "rows_rebuilt": written,
        "next_step": "GET /api/admin/sync-status to confirm",
    }


@router.post("/sync-to-memgraph")
def sync_to_memgraph(request: Request, max_rows: int = 100_000):
    """Reverse direction: rebuild Memgraph from log_current.

    Use this after a Memgraph container reset. Mirrors what the boot hook
    does automatically, but is also reachable by hand for fresh-restored
    Memgraph containers that need the backfill immediately.
    """
    _require_auth(request)
    max_rows = max(1, min(1_000_000, int(max_rows)))
    written = memgraph_service.populate_from_postgres_if_empty(
        max_rows=max_rows,
    )
    return {
        "ok": True,
        "rows_written_to_memgraph": written,
        "next_step": "GET /api/admin/sync-status to confirm",
    }


@router.get("/sync-status")
def sync_status(request: Request):
    """Show counts on both sides plus the *current* source-of-truth direction.

    Returns:
        memgraph_nodes:  total node count in Memgraph (MATCH (n) RETURN count(n))
        memgraph_edges:  total TRANSACTION edges
        log_current_rows: total rows in log_current
        direction: which side ACTUALLY holds data right now. Computed from
                   the live counts, NOT a hardcoded architectural label —
                   so after a Memgraph restart (graph empty, log_current
                   populated) the status line correctly says
                   "log_current → memgraph (mirror)" instead of the
                   confusing "memgraph → log_current" that's still true
                   in steady state but inverted right now.

    Logic:
        both populated         → "memgraph → log_current (mirror)"
                                   (steady state, memgraph is design SoT)
        only memgraph populated → "memgraph → log_current (mirror)"
        only log_current       → "log_current → memgraph (mirror)"
                                   (rebuild graph from PG)
        neither populated      → "unknown (both empty)"
    """
    _require_auth(request)
    try:
        nodes_res = memgraph_service._run_query("MATCH (n) RETURN count(n) AS c")
        memgraph_nodes = int(nodes_res[0]["c"]) if nodes_res else 0
    except Exception:
        memgraph_nodes = None
    try:
        edges_res = memgraph_service._run_query("MATCH ()-[t:TRANSACTION]->() RETURN count(t) AS c")
        memgraph_edges = int(edges_res[0]["c"]) if edges_res else 0
    except Exception:
        memgraph_edges = None
    try:
        log_current_rows = db_service.count_log_current()
    except Exception:
        log_current_rows = None

    mg_has_data = bool(memgraph_edges and memgraph_edges > 0)
    pg_has_data = bool(log_current_rows and log_current_rows > 0)
    if mg_has_data and pg_has_data:
        direction = "memgraph → log_current (mirror)"
    elif pg_has_data:
        direction = "log_current → memgraph (mirror)"
    elif mg_has_data:
        direction = "memgraph → log_current (mirror)"
    else:
        direction = "unknown (both empty)"

    return {
        "memgraph_nodes": memgraph_nodes,
        "memgraph_edges": memgraph_edges,
        "log_current_rows": log_current_rows,
        "direction": direction,
    }


@router.get("/memgraph-index-check")
def memgraph_index_check(request: Request):
    """Probe each `_INDEX_DDL` entry by replaying the parse + checking
    whether the index already exists in Memgraph.

    Diagnostic tool for the VPS-side `[Memgraph] index X skipped: <err>`
    log lines. Returns each entry with one of three statuses:
      - "exists"      → the index is already in the catalog (no-op)
      - "replayed_ok" → fresh CREATE succeeded
      - "error: ..."  → Cypher parse / runtime error (the cause is here)

    The endpoint never throws — it swallows per-DDL failures and reports
    them in the payload so the operator can paste one response into a bug
    ticket rather than scraping `[Memgraph]` log lines.
    """
    _require_auth(request)

    # The same DDL list used by `_get_driver()` on first connect.
    # Keep the copy literal in sync with services/memgraph_service.py
    # `_INDEX_DDL`; updating one without the other will look like drift
    # on dashboards but won't cause wrong answers here.
    _INDEX_DDL = [
        ("User.userId", "CREATE INDEX ON :User(userId);"),
        ("User.fraud_rate", "CREATE INDEX ON :User(fraud_rate);"),
        ("Merchant.name", "CREATE INDEX ON :Merchant(name);"),
        ("Merchant.fraud_rate", "CREATE INDEX ON :Merchant(fraud_rate);"),
        ("TRANSACTION.label", "CREATE INDEX ON :TRANSACTION(label);"),
        ("TRANSACTION.hour", "CREATE INDEX ON :TRANSACTION(hour);"),
        ("TRANSACTION.is_fraud", "CREATE INDEX ON :TRANSACTION(is_fraud);"),
        ("TRANSACTION.log_id", "CREATE INDEX ON :TRANSACTION(log_id);"),
    ]

    results = []
    for label, ddl in _INDEX_DDL:
        status = "unknown"
        error = None
        # 1. Is it already in the catalog?
        try:
            existing = memgraph_service._run_query("SHOW INDEX INFO")
            # `SHOW INDEX INFO` returns one row per index. Memgraph column
            # name varies ("index name", "name", etc.) — match by string
            # membership on the ddl so we don't depend on the exact label.
            already = any(label in str(row) for row in existing)
            if already:
                status = "exists"
        except Exception as e:
            status = "skipped"
            error = f"SHOW INDEX INFO failed: {e}"

        # 2. If not already present, replay the DDL and capture the error.
        if status != "exists":
            try:
                memgraph_service._run_query_unbounded(ddl)
                status = "replayed_ok"
            except Exception as e:
                status = "error"
                error = str(e)

        results.append(
            {
                "label": label,
                "ddl": ddl,
                "status": status,
                "error": error,
            }
        )

    return {
        "ok": True,
        "graph": "memgraph",
        "indexes": results,
        "hint": (
            "If any status is 'error', paste that ddl + error into "
            "a bug ticket — Memgraph community rejects some "
            "index forms (e.g. UNIQUE on-edge, expression indexes)."
        ),
    }


@router.get("/trace-cache")
def trace_cache_info(request: Request):
    """Inspect the per-user Memgraph trace cache.

    Returns:
        size:                   how many entries are cached
        oldest_ttl_remaining:   seconds until the OLDEST cached entry
                                expires (smallest positive)
        newest_ttl_remaining:   seconds until the NEWEST cached entry
                                expires (largest positive)
        keys:                   cached (function, user_id, ?) tuples so
                                the operator can see which user the
                                pipeline is currently warming.

    Read-only — clears go through /trace-cache/clear.
    """
    _require_auth(request)
    stats = memgraph_service._trace_cache_stats()
    # Snapshot keys WITHOUT holding the module lock so we serialize
    # a copy; the next read may differ but never blocks.
    with memgraph_service._trace_cache_lock:
        keys = [list(k) for k in memgraph_service._trace_cache]
    return {
        "ok": True,
        "ttl_sec": memgraph_service._TRACE_CACHE_TTL_SEC_DEFAULT,
        "size": stats["size"],
        "oldest_ttl_remaining": stats["oldest_ttl_remaining"],
        "newest_ttl_remaining": stats["newest_ttl_remaining"],
        "keys": keys,
    }


@router.post("/trace-cache/clear")
def trace_cache_clear(request: Request):
    """Drop every cached trace entry. Use this after a Memgraph backfill
    or a model upgrade so the next inference picks up the fresh graph
    summary instead of a 120s-old cache."""
    _require_auth(request)
    n = memgraph_service.clear_trace_cache()
    return {"ok": True, "cleared": n}
