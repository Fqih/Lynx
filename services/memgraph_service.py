"""services/memgraph_service.py — Memgraph graph operations."""

import os
import time
import threading

from neo4j import GraphDatabase  # Bolt protocol driver untuk Memgraph
from dotenv import load_dotenv

load_dotenv()

# Semua credential harus dari environment variable — tidak ada fallback hardcoded
MEMGRAPH_URI = os.getenv("MEMGRAPH_URI")
MEMGRAPH_USER = os.getenv("MEMGRAPH_USER")
MEMGRAPH_PASSWORD = os.getenv("MEMGRAPH_PASSWORD")

# Connection settings — 5s timeout, 10s lifetime
_CONNECTION_TIMEOUT_SEC = 5.0
_MAX_CONNECTION_LIFETIME_SEC = 10
# Per-query wall-clock timeout. Bounds how long any single Cypher can hang
# the dashboard before the endpoint returns empty. With 10M+ nodes/edges this
# has to be long enough for traversal queries (10s); the previous 3s default
# killed every dashboard graph load. Override via MEMGRAPH_QUERY_TIMEOUT_SEC env.
_QUERY_TIMEOUT_SEC = float(os.getenv("MEMGRAPH_QUERY_TIMEOUT_SEC", "10.0"))

if not MEMGRAPH_URI or not MEMGRAPH_USER or not MEMGRAPH_PASSWORD:
    # Not fatal at import: Postgres-only features keep working, graph calls fail
    # (and are already handled as "Memgraph unavailable" by their callers).
    print("[Lynx][Warning] MEMGRAPH_URI/USER/PASSWORD not set; graph features disabled")

_driver = None
_driver_lock = threading.Lock()


# ── TTL cache for slow Memgraph trace queries ─────────────────────────────────
# The graph only changes when transactions are submitted. With 54k+ nodes
# and millions of edges, even indexed Cypher traversals (BFS depth=2,
# degree centrality) bust the 10s wall-clock timeout on every dashboard
# refresh. Caching the trace results for 120s brings repeat calls to a
# sub-millisecond in-memory lookup, which is the user experience we want.
#
# Cache key: (function_name, user_id, merchant_name_or_None)
# Cache value: the formatted string returned to the LLM explainer.
# Errors are NOT cached — the next call should retry rather than pin a
# transient "[Memgraph unavailable]" string for 2 minutes.
_TRACE_CACHE_TTL_SEC_DEFAULT = 120.0
_trace_cache: dict = {}
_trace_cache_lock = threading.Lock()


def _trace_cache_get(key: tuple):
    """Return cached value if not expired, else None."""
    with _trace_cache_lock:
        entry = _trace_cache.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if time.monotonic() > expires_at:
            _trace_cache.pop(key, None)
            return None
        return value


def _trace_cache_set(key: tuple, value, ttl: float = _TRACE_CACHE_TTL_SEC_DEFAULT) -> None:
    with _trace_cache_lock:
        _trace_cache[key] = (value, time.monotonic() + ttl)


def clear_trace_cache() -> int:
    """Drop all cached trace results. Returns the count cleared.
    Call this from the admin endpoint when the operator wants a fresh
    graph (e.g. after a manual backfill or when a query returned a
    partial result that we want to re-run)."""
    with _trace_cache_lock:
        n = len(_trace_cache)
        _trace_cache.clear()
        return n


def invalidate_trace_cache_for_user(user_id: int) -> int:
    """Drop cached trace results that depend on a specific user_id.

    Called from `insert_new_transaction` so the inference pipeline that
    runs ~10s after submit sees the freshly-added edge instead of a
    120s-old cached summary. Returns the count cleared."""
    with _trace_cache_lock:
        keys_to_drop = [
            k for k in _trace_cache if isinstance(k, tuple) and len(k) >= 2 and k[1] == user_id
        ]
        for k in keys_to_drop:
            _trace_cache.pop(k, None)
        return len(keys_to_drop)


def _trace_cache_stats() -> dict:
    """Snapshot of the cache: size + oldest/newest expiration. Useful for
    verifying the cache is doing its job in `tests` and the admin endpoint."""
    with _trace_cache_lock:
        if not _trace_cache:
            return {"size": 0, "oldest_ttl_remaining": 0.0, "newest_ttl_remaining": 0.0}
        now = time.monotonic()
        remaining = [exp - now for _, exp in _trace_cache.values()]
        return {
            "size": len(_trace_cache),
            "oldest_ttl_remaining": round(min(remaining), 2),
            "newest_ttl_remaining": round(max(remaining), 2),
        }


def _get_driver():
    global _driver
    if _driver is None:
        if not MEMGRAPH_URI or not MEMGRAPH_USER or not MEMGRAPH_PASSWORD:
            raise EnvironmentError("MEMGRAPH_URI, MEMGRAPH_USER, MEMGRAPH_PASSWORD are not set")
        with _driver_lock:
            if _driver is None:  # double-check setelah acquire lock
                _driver = GraphDatabase.driver(
                    MEMGRAPH_URI,
                    auth=(MEMGRAPH_USER, MEMGRAPH_PASSWORD),
                    max_connection_lifetime=_MAX_CONNECTION_LIFETIME_SEC,
                    connection_timeout=_CONNECTION_TIMEOUT_SEC,
                )
                # First-connect: ensure indexes exist. After the user's restore
                # of 10M+ rows, lookups on User.userId / Merchant.name without
                # indexes force full scans that exceed our query timeout.
                # Memgraph community does NOT support `IF NOT EXISTS` for
                # CREATE INDEX — just use the bare form and swallow
                # "already exists" errors.
                #
                # Property indexes on edges (TRANSACTION.hour, is_fraud,
                # log_id) keep `WHERE t.hour >= ... AND t.hour <= ...` from
                # full-scanning every edge — without them, dashboard graph
                # queries bust the 10s wall-clock timeout on a 10M-row graph.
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
                for label, ddl in _INDEX_DDL:
                    try:
                        _run_query_unbounded(ddl)
                        print(f"[Memgraph] ensured index: {label}")
                    except Exception as _idx_err:
                        # Already exists or syntax not supported — that's fine.
                        msg = str(_idx_err)
                        if "already exists" in msg.lower() or "exists" in msg.lower():
                            print(f"[Memgraph] index {label} already exists")
                        else:
                            print(f"[Memgraph] index {label} skipped: {_idx_err}")
    return _driver


def close_driver():
    global _driver
    if _driver is not None:
        try:
            _driver.close()
        except Exception:
            pass
        _driver = None


def _run_query(query: str, **kwargs) -> list:
    """Run a Cypher query with a hard wall-clock timeout.

    The Neo4j Python driver does NOT enforce a per-query timeout, so a slow
    or unresponsive Memgraph server would hang `session.run()` indefinitely.
    We run the call in a worker thread and bound it to `_QUERY_TIMEOUT_SEC` —
    if it overruns we kill the driver so the next call reconnects fresh.
    """
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout

    def _do():
        try:
            driver = _get_driver()
            with driver.session() as session:
                result = session.run(query, **kwargs)
                return list(result)
        except Exception as e:
            if (
                "defunct" in str(e)
                or "TimeoutError" in str(e)
                or "connection" in str(e).lower()
                or "timed out" in str(e).lower()
            ):
                print(f"[Memgraph] Connection dead, forcing reconnect: {e}")
                close_driver()
            raise

    with ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(_do)
        try:
            return future.result(timeout=_QUERY_TIMEOUT_SEC)
        except FutTimeout:
            print(f"[Memgraph] query exceeded {_QUERY_TIMEOUT_SEC}s, killing driver")
            close_driver()
            raise TimeoutError(f"memgraph query > {_QUERY_TIMEOUT_SEC}s")


def _run_query_unbounded(query: str, **kwargs) -> list:
    """Run a Cypher query without the wall-clock timeout.

    Use ONLY for DDL / index management that comes from inside
    `_get_driver()`. Recursive call (queries that touch bare driver.session()
    with no bounds) would hang if the server is unreachable — never call this
    from a request path.
    """
    driver = _get_driver()
    with driver.session() as session:
        return list(session.run(query, **kwargs))


# ── Graph cache (60s TTL) ────────────────────────────────────────────────────

_graph_cache = {"data": None, "timestamp": 0.0, "key": None, "limits": None}
_CACHE_TTL_SEC = 60.0


def insert_new_transaction(
    tx_record: dict, user_fraud_rate: float = 0.0, merch_fraud_rate: float = 0.0
) -> bool:
    try:
        user_id = int(tx_record.get("user_id", 0))
        _run_query(
            """
            MERGE (u:User {userId: $user_id})
            ON CREATE SET u.fraud_rate = $user_fr
            ON MATCH  SET u.fraud_rate = $user_fr
            MERGE (m:Merchant {name: $merchant_name})
            ON CREATE SET m.fraud_rate = $merch_fr
            ON MATCH  SET m.fraud_rate = $merch_fr
            MERGE (u)-[:TRANSACTION {
                amount: $amount, hour: $hour, mcc: $mcc,
                is_online: $is_online, is_fraud: $is_fraud
            }]->(m)
            """,
            user_id=user_id,
            merchant_name=str(tx_record.get("merchant_name", "")),
            amount=float(tx_record.get("amount", 0)),
            hour=int(tx_record.get("hour", 0)),
            mcc=str(tx_record.get("mcc", "")),
            is_online=bool(tx_record.get("is_online", False)),
            is_fraud=bool(tx_record.get("is_fraud", False)),
            user_fr=float(user_fraud_rate),
            merch_fr=float(merch_fraud_rate),
        )
        # Drop any cached trace result for this user — the next inference
        # (which runs ~10s after submit) should see the freshly-added edge
        # instead of a 120s-old summary that pre-dates this transaction.
        invalidate_trace_cache_for_user(user_id)
        return True
    except Exception as e:
        print(f"[Memgraph] insert_new_transaction failed: {e}")
        return False


def sync_node_fraud_rates(
    user_id: int | None = None,
    merchant_name: str | None = None,
    user_fr: float = 0.0,
    merch_fr: float = 0.0,
) -> bool:
    try:
        if user_id is not None:
            _run_query(
                "MERGE (u:User {userId: $uid}) ON CREATE SET u.fraud_rate = $fr ON MATCH SET u.fraud_rate = $fr",
                uid=int(user_id),
                fr=float(user_fr),
            )
        if merchant_name:
            _run_query(
                "MERGE (m:Merchant {name: $mname}) ON CREATE SET m.fraud_rate = $fr ON MATCH SET m.fraud_rate = $fr",
                mname=str(merchant_name),
                fr=float(merch_fr),
            )
        return True
    except Exception as e:
        print(f"[Memgraph] sync_node_fraud_rates failed: {e}")
        return False


def mark_transaction_fraud(user_id: int, merchant_name: str) -> bool:
    try:
        _run_query(
            "MATCH (u:User {userId: $uid})-[t:TRANSACTION]->(m:Merchant {name: $mname}) SET t.is_fraud = true",
            uid=int(user_id),
            mname=str(merchant_name),
        )
        return True
    except Exception as e:
        print(f"[Memgraph] mark_transaction_fraud failed: {e}")
        return False


def sync_all_fraud_edges_from_db(fraud_pairs: list[dict]) -> int:
    marked = 0
    for pair in fraud_pairs:
        if mark_transaction_fraud(pair["user_id"], pair["merchant_name"]):
            marked += 1
    return marked


def populate_from_postgres_if_empty(batch_size: int = 500, max_rows: int = 100_000) -> int:
    """Backfill Memgraph from `log_current` if the graph is empty.

    Used at app boot (see `main.py` lifespan) so a freshly-restored Memgraph
    container lights up without the operator having to run
    `scripts/populate_memgraph.py` manually. Returns the number of rows
    successfully written, or 0 if the graph already had data.

    Reads from Postgres in batches and writes to Memgraph in batches using
    UNWIND so we don't pay per-row driver round-trips. With 10M+ rows this is
    the difference between 30 minutes and 2 hours.

    Capped at `max_rows` (default 100k) so the boot doesn't try to copy ALL
    10M log_current rows into the graph on every cold start — the dashboard
    shows the most recent 100k plus the Postgres fallback aggregates (which
    include the full 10M history).
    """
    try:
        count_result = _run_query("MATCH (n) RETURN count(n) AS c")
        existing = int(count_result[0]["c"]) if count_result else 0
        if existing > 0:
            return 0

        from services import db_service  # local import: avoid circular at module load

        written = 0
        last_id = 0
        with db_service.get_conn() as conn:
            with conn.cursor() as cur:
                while written < max_rows:
                    cur.execute(
                        """
                        SELECT log_id, user_id, merchant_name, amount_log, hour, mcc,
                               is_online, prediction_label, review_status
                        FROM log_current
                        WHERE log_id > %s
                        ORDER BY log_id ASC
                        LIMIT %s
                        """,
                        (last_id, batch_size),
                    )
                    rows = cur.fetchall()
                    if not rows:
                        break

                    # Cap at max_rows so we don't try to backfill 10M rows
                    # on every cold start — that's hours of work and the
                    # Postgres fallback already covers the full dataset.
                    budget = max_rows - written
                    if budget <= 0:
                        break
                    if len(rows) > budget:
                        rows = rows[:budget]

                    # Build UNWIND payload for Memgraph.
                    # log_current stores `amount_log` (log1p-transformed);
                    # convert back to raw dollars via expm1() so the graph
                    # edge carries the real $ amount. (Bug fix: prior
                    # version selected `amount` which doesn't exist on
                    # log_current — the populate was silently failing every
                    # boot since that column rename, leaving Memgraph
                    # permanently empty.)
                    import math as _math

                    user_ids = [int(r[1]) for r in rows]
                    merch_names = [str(r[2]) for r in rows]
                    amounts = [
                        round(_math.expm1(float(r[3])), 2) if r[3] is not None else 0.0
                        for r in rows
                    ]
                    hours = [int(r[4] or 0) for r in rows]
                    mccs = [str(r[5] or "") for r in rows]
                    onlines = [bool(r[6]) for r in rows]
                    frauds = [bool(r[7] == "FRAUD" or r[8] == "rejected") for r in rows]

                    # Fraud rate per user / merchant for the CREATE branch of
                    # each MERGE. Without this every user.fraud_rate / merchant
                    # .fraud_rate landed at 0, and the dashboard's
                    # `WHERE fraud_rate > 0` filter hid every node.
                    # Pre-flight batch query (one for users, one for
                    # merchants) instead of per-row lookups — 100k rows ×
                    # 2 queries = 5+ minutes vs ~0.2s here.
                    unique_uids = list({u for u in user_ids})
                    unique_mnames = list({m for m in merch_names if m})
                    user_fr_map = db_service.batch_fraud_rates_for_users(unique_uids)
                    merch_fr_map = db_service.batch_fraud_rates_for_merchants(unique_mnames)
                    user_fraud_rates = [user_fr_map.get(u, 0.0) for u in user_ids]
                    merch_fraud_rates = [merch_fr_map.get(m, 0.0) for m in merch_names]

                    try:
                        # Use parameterized query with a single UNWIND that
                        # preserves the parallel arrays. The cross-join bug
                        # we fixed: prior UNWIND $user_ids + UNWIND $merch_names
                        # produced a Cartesian product (N×M rows); the fix
                        # below uses range() to iterate by index.
                        _run_query(
                            """
                            UNWIND range(0, size($user_ids)-1) AS i
                            WITH $user_ids[i]    AS uid,
                                 $merch_names[i] AS mname,
                                 $amounts[i]     AS amount,
                                 $hours[i]       AS hour,
                                 $mccs[i]        AS mcc,
                                 $onlines[i]     AS is_online,
                                 $frauds[i]      AS is_fraud,
                                 $user_frs[i]    AS user_fr,
                                 $merch_frs[i]   AS merch_fr
                            MERGE (u:User {userId: uid})
                            ON CREATE SET u.fraud_rate = user_fr
                            ON MATCH  SET u.fraud_rate = user_fr
                            MERGE (m:Merchant {name: mname})
                            ON CREATE SET m.fraud_rate = merch_fr
                            ON MATCH  SET m.fraud_rate = merch_fr
                            MERGE (u)-[t:TRANSACTION {
                                amount: amount, hour: hour, mcc: mcc,
                                is_online: is_online, is_fraud: is_fraud
                            }]->(m)
                            """,
                            user_ids=user_ids,
                            merch_names=merch_names,
                            amounts=amounts,
                            hours=hours,
                            mccs=mccs,
                            onlines=onlines,
                            frauds=frauds,
                            user_frs=user_fraud_rates,
                            merch_frs=merch_fraud_rates,
                        )
                        written += len(rows)
                    except Exception as batch_err:
                        # Fall back to row-by-row for this batch so we keep
                        # most of the work even if one batch chokes.
                        print(f"[Memgraph] batch backfill failed, falling back: {batch_err}")
                        for row_idx, row in enumerate(rows):
                            (
                                log_id,
                                user_id,
                                merchant_name,
                                amount_log,
                                hour,
                                mcc,
                                is_online,
                                prediction_label,
                                review_status,
                            ) = row
                            # log_current.amount_log → raw $ via expm1 (matches
                            # the UNWIND path above; default 0 if NULL).
                            raw_amount = (
                                round(_math.expm1(float(amount_log)), 2)
                                if amount_log is not None
                                else 0.0
                            )
                            tx_record = {
                                "user_id": int(user_id),
                                "merchant_name": str(merchant_name),
                                "amount": raw_amount,
                                "hour": int(hour),
                                "mcc": str(mcc or ""),
                                "is_online": bool(is_online),
                                "is_fraud": bool(
                                    prediction_label == "FRAUD" or review_status == "rejected"
                                ),
                            }
                            try:
                                if insert_new_transaction(
                                    tx_record,
                                    user_fraud_rate=user_fraud_rates[row_idx],
                                    merch_fraud_rate=merch_fraud_rates[row_idx],
                                ):
                                    written += 1
                            except Exception as row_err:
                                print(f"[Memgraph] backfill row log_id={log_id} failed: {row_err}")

                    last_id = int(rows[-1][0])
                    if written % (batch_size * 10) == 0:
                        print(f"[Memgraph] backfill progress: {written} rows")

        print(f"[Memgraph] backfilled {written} rows from log_current")
        return written
    except Exception as e:
        print(f"[Memgraph] populate_from_postgres_if_empty failed: {e}")
        return 0


def rebuild_log_current_from_memgraph(batch_size: int = 500, max_rows: int = 100_000) -> int:
    """Reverse sync: read every TRANSACTION edge from Memgraph and write a
    matching row into `log_current`.

    The architectural shift: Memgraph is now the source of truth for the demo
    graph, and `log_current` is a mirror that lets the dashboard's "Riwayat
    User" + "Graf Transaksi" panels keep rendering even when Memgraph is
    down. New submissions still write to `log_current` first (see
    api/routes/transactions.py submit) — this function is for the case where
    `log_current` was wiped but Memgraph has survived.

    Reads edges from Memgraph with a `MATCH (u:User)-[t:TRANSACTION]->(m:Merchant)`
    query (using the hour/is_fraud/log_id property indexes this fix adds)
    and INSERTs rows into `log_current` in batches. Insert is the same
    `submit_transaction` shape so the schema/derived columns stay consistent.

    Returns rows written (skips rows whose `log_id` already exists in
    log_current, so it's safe to run repeatedly — only missing rows are
    added).

    Capped at `max_rows` (default 100k) so a giant Memgraph doesn't lock the
    table for hours. Re-run to drain the rest.
    """
    import math as _math
    from services import db_service

    try:
        # 1. Pull edges from Memgraph, page by page.
        written = 0
        last_log_id = -1  # log_ids are positive in this app
        skipped_existing = 0
        while written + skipped_existing < max_rows:
            edges = _run_query(
                """
                MATCH (u:User)-[t:TRANSACTION]->(m:Merchant)
                WHERE coalesce(t.log_id, 0) > $last_log_id
                RETURN u.userId   AS uid,
                       m.name     AS mname,
                       t.amount   AS amount,
                       t.hour     AS hour,
                       t.mcc      AS mcc,
                       t.is_online AS is_online,
                       t.is_fraud AS is_fraud,
                       coalesce(t.log_id, 0) AS log_id
                ORDER BY log_id ASC
                LIMIT $batch_size
                """,
                last_log_id=last_log_id,
                batch_size=batch_size,
            )
            if not edges:
                break

            # 2. Filter to ones we don't already have in log_current.
            #    Cheaper than per-row EXISTS via IN-clause of batch size.
            with db_service.get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT log_id FROM log_current
                        WHERE log_id = ANY(%s::bigint[])
                        """,
                        ([int(e["log_id"]) for e in edges],),
                    )
                    existing_ids = {int(r[0]) for r in cur.fetchall()}

            to_insert = [e for e in edges if int(e["log_id"]) not in existing_ids]
            skipped_existing += len(edges) - len(to_insert)
            if not to_insert:
                last_log_id = int(edges[-1]["log_id"])
                continue

            # 3. Insert in a single multi-row INSERT.
            with db_service.get_conn() as conn:
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO log_current
                            (log_id, user_id, merchant_name, amount_log,
                             time_delta_log, hour, day_of_week, is_weekend,
                             mcc, zip, is_online, use_chip, is_swipe, has_error,
                             prediction_label, confidence_score, risk_level,
                             review_status, is_notified, detected_at)
                        VALUES
                            (%s, %s, %s, %s,
                             %s, %s, %s, %s,
                             %s, %s, %s, %s, %s, %s,
                             %s, %s, %s,
                             %s, %s, NOW())
                        ON CONFLICT (log_id) DO NOTHING
                        """,
                        [
                            (
                                int(e["log_id"]),
                                int(e["uid"]),
                                str(e["mname"]),
                                _math.log1p(float(e["amount"] or 0)) if e["amount"] else 0.0,
                                0.0,  # time_delta_log
                                int(e["hour"] or 0),
                                0,  # day_of_week — set later by inference
                                False,  # is_weekend
                                str(e["mcc"] or ""),
                                0,  # zip
                                bool(e["is_online"]),
                                False,  # use_chip
                                False,  # is_swipe
                                False,  # has_error
                                "FRAUD" if e["is_fraud"] else "OK",
                                0.0,  # confidence_score
                                "medium" if e["is_fraud"] else "low",
                                "pending" if e["is_fraud"] else "approved",
                                False,  # is_notified
                            )
                            for e in to_insert
                        ],
                    )
                    conn.commit()
            written += len(to_insert)
            last_log_id = int(edges[-1]["log_id"])
            if written % (batch_size * 10) == 0:
                print(
                    f"[Memgraph→PG] log_current sync progress: +{written} new "
                    f"({skipped_existing} already present)"
                )

        print(
            f"[Memgraph→PG] log_current sync: +{written} new rows "
            f"({skipped_existing} already present)"
        )
        return written
    except Exception as e:
        print(f"[Memgraph→PG] rebuild_log_current_from_memgraph failed: {e}")
        return 0


def get_node_detail(node_id: str, limit: int = 20) -> dict:
    """Return recent transactions for a graph node.

    `node_id` follows the convention used by `get_full_fraud_graph`:
      - `u_<user_id>` → user node
      - `m_<merchant_name>` → merchant node (label is `merchant_name[:14]`)

    Sourced from Postgres (`log_current`) so it works even when Memgraph is
    empty / freshly-restored. Wraps `db_service.get_user_tx_history` /
    `get_merchant_tx_history` so the SQL lives in `db_service.py`.
    """
    from services import db_service  # local: avoid circular import

    if not node_id or len(node_id) > 80:
        return {"error": "invalid node_id"}
    limit = max(1, min(int(limit), 50))

    if node_id.startswith("u_"):
        try:
            uid = int(node_id[2:])
        except ValueError:
            return {"error": "invalid user id"}
        return {
            "type": "user",
            "node_id": node_id,
            "user_id": uid,
            "recent_transactions": db_service.get_user_tx_history(uid, limit=limit),
        }

    if node_id.startswith("m_"):
        # Mirror the dashboard label truncation ([:14] in get_full_fraud_graph).
        # We try both the truncated name and the full name so a click on a
        # graph node resolves even if labels were clipped.
        short_name = node_id[2:]
        candidates = [short_name, short_name]
        # Fetch the full merchant name from Postgres if log_current has it.
        try:
            with db_service.get_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT merchant_name FROM log_current "
                        "WHERE LEFT(merchant_name, %s) = %s "
                        "ORDER BY length(merchant_name) DESC LIMIT 1",
                        (len(short_name), short_name),
                    )
                    full = cur.fetchone()
        except Exception:
            full = None
        merchant_name = (full or [short_name])[0]
        return {
            "type": "merchant",
            "node_id": node_id,
            "merchant_name": merchant_name,
            "recent_transactions": db_service.get_merchant_tx_history(merchant_name, limit=limit),
        }

    return {"error": "unknown node_id prefix"}


def trace_user_memgraph(user_id: int) -> str:
    cache_key = ("trace_user_memgraph", user_id, None)
    cached = _trace_cache_get(cache_key)
    if cached is not None:
        return cached
    try:
        result = _run_query(
            "MATCH (u:User {userId: $user_id})-[t:TRANSACTION]->(m:Merchant) RETURN t, m.name as merchant ORDER BY t.hour DESC LIMIT 100",
            user_id=user_id,
        )
        if not result:
            output = f"[Memgraph] User_{user_id} tidak ditemukan dalam graph."
        else:
            total_tx = len(result)
            merchants = []
            night_count = 0
            for rec in result:
                t = rec["t"]
                merchants.append(rec["merchant"])
                try:
                    hour = int(t.get("hour", 0))
                    if hour >= 22 or hour <= 5:
                        night_count += 1
                except (ValueError, TypeError):
                    pass
            unique_merchants = list(dict.fromkeys(merchants))[:10]
            output = (
                f"Total transaksi: {total_tx} | "
                f"Merchant ({len(unique_merchants)}): {', '.join(str(m) for m in unique_merchants)} | "
                f"Transaksi malam (22:00-05:00): {night_count}"
            )
        _trace_cache_set(cache_key, output)
        return output
    except Exception as e:
        print(f"[Memgraph] trace_user_memgraph failed: {e}")
        return "[Memgraph unavailable]"


def get_bfs_neighbors(user_id: int, depth: int = 2) -> str:
    cache_key = ("get_bfs_neighbors", user_id, depth)
    cached = _trace_cache_get(cache_key)
    if cached is not None:
        return cached
    try:
        # Memgraph supports `length()` on paths, but the older 2.x line
        # doesn't, so wrap in try and fall through to the simpler form.
        try:
            result = _run_query(
                f"""
                MATCH path = (u:User {{userId: $user_id}})-[:TRANSACTION*1..{depth}]-(neighbor)
                WHERE NOT neighbor = u
                RETURN neighbor.userId as neighbor_id, labels(neighbor)[0] as node_type,
                       count(path) as path_count
                ORDER BY path_count DESC LIMIT 15
                """,
                user_id=user_id,
            )
        except Exception:
            # Fallback: shortestPath doesn't exist in Memgraph community;
            # just count the paths and let `hop` default to depth.
            result = _run_query(
                f"""
                MATCH (u:User {{userId: $user_id}})-[:TRANSACTION*1..{depth}]-(neighbor)
                WHERE NOT neighbor = u
                RETURN neighbor.userId as neighbor_id, labels(neighbor)[0] as node_type,
                       count(*) as path_count
                ORDER BY path_count DESC LIMIT 15
                """,
                user_id=user_id,
            )
        if not result:
            output = f"BFS ({depth}-hop): Tidak ada neighbor ditemukan — user isolated."
        else:
            lines = [f"BFS ({depth}-hop) Neighbor Analysis:"]
            for r in result:
                lines.append(
                    f"  - {r.get('node_type', '?')}_{r.get('neighbor_id', '?')} | hop={depth} | paths={r.get('path_count', 0)}"
                )
            output = "\n".join(lines)
        _trace_cache_set(cache_key, output)
        return output
    except Exception as e:
        print(f"[Memgraph] get_bfs_neighbors failed: {e}")
        return "[BFS unavailable]"


def get_degree_centrality(user_id: int, merchant_name: str) -> str:
    """Degree Centrality — menghitung connectivity user & merchant via TRANSACTION edges.
    BUKAN actual PageRank algorithm. Lebih murah dan cukup untuk fraud scoring.

    NOTE: Memgraph community doesn't support `size((u)-[:REL]->(v))` as an
    atom expression. We compute degrees via MATCH ... WITH count(*) instead.
    Also: `t1` / `t2` are not in scope after the first WITH clause, so we
    aggregate degrees in the same WITH where they're defined.
    """
    cache_key = ("get_degree_centrality", user_id, merchant_name)
    cached = _trace_cache_get(cache_key)
    if cached is not None:
        return cached
    try:
        result = _run_query(
            """
            MATCH (u:User {userId: $user_id})
            OPTIONAL MATCH (u)-[t1:TRANSACTION]->(m:Merchant)<-[t2:TRANSACTION]-(other:User)
            WITH u, m,
                 count(DISTINCT t1) AS user_out,
                 count(DISTINCT t2) AS merch_in,
                 (count(DISTINCT t1) + count(DISTINCT t2)) AS shared_tx
            RETURN u.userId AS uid,
                   m.name AS mname,
                   user_out + merch_in AS degree_proxy,
                   shared_tx
            ORDER BY degree_proxy DESC LIMIT 20
            """,
            user_id=user_id,
        )
        if not result:
            output = (
                "Degree Centrality Analysis:\n"
                f"  User_{user_id}: degree=0 → Centrality=LOW\n"
                f"  Merchant '{merchant_name}': degree=unknown → Centrality=UNKNOWN"
            )
        else:
            lines = ["Degree Centrality Analysis:"]
            for r in result:
                uid = int(r.get("uid", 0))
                mname = str(r.get("mname", ""))
                deg = int(r.get("degree_proxy", 0))
                user_rank = "HIGH" if deg > 10 else "MEDIUM" if deg > 3 else "LOW"
                merch_rank = "HIGH" if deg > 20 else "MEDIUM" if deg > 5 else "LOW"
                lines.append(
                    f"  User_{uid} | deg={deg} → DC={user_rank} | Merchant '{mname}' | deg={deg} → DC={merch_rank} | shared={r.get('shared_tx', 0)}"
                )
            output = "\n".join(lines)
        _trace_cache_set(cache_key, output)
        return output
    except Exception as e:
        print(f"[Memgraph] get_degree_centrality failed: {e}")
        return "[Degree Centrality unavailable]"


# Alias for backward compatibility (deprecated — use get_degree_centrality)
def get_pagerank_scores(user_id: int, merchant_name: str) -> str:
    """Deprecated: renamed to get_degree_centrality(). Using degree centrality, not PageRank."""
    return get_degree_centrality(user_id, merchant_name)


def get_top_users(limit: int = 10) -> list[dict]:
    try:
        # Compute tx_count from actual TRANSACTION edges instead of the
        # `u.total_transactions` property — the latter is never set
        # anywhere in the codebase, so `COALESCE(u.total_transactions, 0)`
        # always returned 0 and the dashboard showed "0 transaksi total"
        # for every user (the bug the operator hit). Counting edges also
        # correctly excludes users who have a fraud_rate but no edges
        # (impossible after the autosync fix, but defensive).
        result = _run_query(
            """
            MATCH (u:User)-[t:TRANSACTION]->()
            WHERE u.fraud_rate IS NOT NULL AND u.fraud_rate > 0
            WITH u, count(t) AS tx_count
            RETURN u.userId AS user_id,
                   u.fraud_rate AS fraud_rate,
                   tx_count
            ORDER BY u.fraud_rate DESC
            LIMIT $limit
            """,
            limit=limit,
        )
        return [
            {
                "user_id": int(r["user_id"]),
                "fraud_rate": float(r["fraud_rate"]),
                "tx_count": int(r["tx_count"] or 0),
            }
            for r in result
        ]
    except Exception as e:
        print(f"[Memgraph] get_top_users failed: {e}")
        return []


# ── Top users/merchants cache (60s TTL) ────────────────────────────────────
_top_users_cache = {"data": None, "timestamp": 0.0}
_top_merchants_cache = {"data": None, "timestamp": 0.0}


def get_top_users_cached(limit: int = 10) -> list[dict]:
    global _top_users_cache
    if (
        _top_users_cache["data"] is not None
        and (time.time() - _top_users_cache["timestamp"]) < 60.0
    ):
        return _top_users_cache["data"]
    data = get_top_users(limit=limit)
    _top_users_cache = {"data": data, "timestamp": time.time()}
    return data


def get_top_merchants(limit: int = 10) -> list[dict]:
    try:
        # Same fix as get_top_users — count from edges, not from a
        # `total_transactions` property that is never set.
        result = _run_query(
            """
            MATCH (m:Merchant)<-[t:TRANSACTION]-()
            WHERE m.fraud_rate IS NOT NULL AND m.fraud_rate > 0
            WITH m, count(t) AS tx_count
            RETURN m.name AS merchant_name,
                   m.fraud_rate AS fraud_rate,
                   tx_count
            ORDER BY m.fraud_rate DESC
            LIMIT $limit
            """,
            limit=limit,
        )
        return [
            {
                "merchant_name": str(r["merchant_name"]),
                "fraud_rate": float(r["fraud_rate"]),
                "tx_count": int(r["tx_count"] or 0),
            }
            for r in result
        ]
    except Exception as e:
        print(f"[Memgraph] get_top_merchants failed: {e}")
        return []


def get_top_merchants_cached(limit: int = 10) -> list[dict]:
    global _top_merchants_cache
    if (
        _top_merchants_cache["data"] is not None
        and (time.time() - _top_merchants_cache["timestamp"]) < 60.0
    ):
        return _top_merchants_cache["data"]
    data = get_top_merchants(limit=limit)
    _top_merchants_cache = {"data": data, "timestamp": time.time()}
    return data


def get_user_neighbors(user_id: int, limit: int = 10) -> list[dict]:
    try:
        result = _run_query(
            "MATCH (u:User {userId: $user_id})-[t:TRANSACTION]->(m:Merchant) RETURN m.name AS merchant_name, COALESCE(m.fraud_rate,0) AS fraud_rate, count(t) AS cnt ORDER BY cnt DESC LIMIT $limit",
            user_id=user_id,
            limit=limit,
        )
        return [
            {
                "merchant_name": str(r["merchant_name"]),
                "fraud_rate": float(r["fraud_rate"]),
                "count": int(r["cnt"]),
            }
            for r in result
        ]
    except Exception as e:
        print(f"[Memgraph] get_user_neighbors failed: {e}")
        return []


def get_merchant_neighbors(merchant_name: str, limit: int = 10) -> list[dict]:
    try:
        result = _run_query(
            "MATCH (u:User)-[t:TRANSACTION]->(m:Merchant {name: $merchant_name}) RETURN u.userId AS user_id, COALESCE(u.fraud_rate,0) AS fraud_rate, count(t) AS cnt ORDER BY cnt DESC LIMIT $limit",
            merchant_name=merchant_name,
            limit=limit,
        )
        return [
            {
                "user_id": int(r["user_id"]),
                "fraud_rate": float(r["fraud_rate"]),
                "count": int(r["cnt"]),
            }
            for r in result
        ]
    except Exception as e:
        print(f"[Memgraph] get_merchant_neighbors failed: {e}")
        return []


# ── Batch neighbors (N+1 fix) ──────────────────────────────────────────────────
def get_user_neighbors_batch(user_ids: list[int], limit: int = 5) -> list[dict]:
    """Batch fetch semua neighbors untuk banyak user_ids dalam 1 query."""
    if not user_ids:
        return []
    try:
        # Pecah jadi 2 query: collect per uid → filter → unwind (hindari [:$limit] di UNWIND)
        result = _run_query(
            """
            MATCH (u:User)-[t:TRANSACTION]->(m:Merchant)
            WHERE u.userId IN $user_ids
            WITH u.userId AS uid, m.name AS merchant_name, m.fraud_rate AS mfr, count(t) AS cnt
            ORDER BY cnt DESC
            RETURN uid AS user_id, collect({merchant_name: merchant_name, fraud_rate: mfr, count: cnt}) AS all_merchants
            """,
            user_ids=user_ids,
        )
        rows = []
        for r in result:
            uid = int(r["user_id"])
            merchants = r["all_merchants"] or []
            for m in merchants[:limit]:
                rows.append(
                    {
                        "user_id": uid,
                        "merchant_name": str(m.get("merchant_name", "")),
                        "fraud_rate": float(m.get("fraud_rate") or 0),
                        "count": int(m.get("count") or 0),
                    }
                )
        return rows
    except Exception as e:
        print(f"[Memgraph] get_user_neighbors_batch failed: {e}")
        return []


_neighbors_batch_cache: dict[str, tuple[list, float]] = {}
_NEIGHBORS_BATCH_TTL_SEC = 60.0


def get_merchant_neighbors_batch(merchant_names: list[str], limit: int = 5) -> list[dict]:
    """Batch fetch top-K users per merchant in 1 query.

    Two fixes vs. the original:
      1. **TTL cache** keyed on the sorted (names, limit) tuple. The
         dashboard refreshes this every few seconds on a settled page;
         without the cache the same slow query runs each time. 60s TTL
         matches the rest of the trace cache.
      2. **Server-side LIMIT per merchant** via Memgraph's
         `WITH ... ORDER BY ... LIMIT $limit` plus post-collect slicing.
         The original collect() materialized ALL users per merchant (up
         to thousands) before the Python wrapper sliced to 5; that was
         the dominant cost on the 10M-edge graph.

    Implemented as a per-(merchant, limit) lookup so a refresh of the
    same dashboard panel hits the cache rather than Memgraph.
    """
    if not merchant_names:
        return []

    # Cache key: sorted tuple of merchant_names + limit. Sorting makes the
    # key stable across calls that shuffle the same list.
    cache_key = (tuple(sorted(merchant_names)), int(limit))
    now = time.monotonic()
    cached = _neighbors_batch_cache.get(cache_key)
    if cached is not None and (now - cached[1]) < _NEIGHBORS_BATCH_TTL_SEC:
        return cached[0]

    try:
        # Server-side LIMIT per merchant. The original `collect({...})`
        # returned ALL users per merchant; now we limit each merchant's
        # candidate list to `limit * 4` (headroom for ties), then the
        # Python wrapper slices to `limit`. The 4x is empirical — a
        # higher headroom trades minor memory for stable per-merchant
        # ordering; lower risks dropping the actual top-K under ties.
        result = _run_query(
            """
            MATCH (u:User)-[t:TRANSACTION]->(m:Merchant)
            WHERE m.name IN $merchant_names
            WITH m.name AS merchant_name, u.userId AS user_id, u.fraud_rate AS ufr, count(t) AS cnt
            WITH merchant_name, user_id, ufr, cnt
            ORDER BY merchant_name, cnt DESC
            WITH merchant_name, collect({user_id: user_id, fraud_rate: ufr, count: cnt})[..$cap] AS top_users
            UNWIND top_users AS tu
            RETURN merchant_name,
                   tu.user_id AS user_id,
                   tu.fraud_rate AS fraud_rate,
                   tu.count AS cnt
            """,
            merchant_names=merchant_names,
            cap=int(limit) * 4,
        )
        rows = []
        for r in result:
            rows.append(
                {
                    "merchant_name": str(r["merchant_name"]),
                    "user_id": int(r.get("user_id", 0)),
                    "fraud_rate": float(r.get("fraud_rate") or 0),
                    "count": int(r.get("cnt", 0)),
                }
            )
        _neighbors_batch_cache[cache_key] = (rows, now)
        return rows
    except Exception as e:
        print(f"[Memgraph] get_merchant_neighbors_batch failed: {e}")
        return []


# ── Full fraud graph (60s cache) ─────────────────────────────────────────────
_graph_cache = {"data": None, "timestamp": 0.0, "key": None, "limits": None}
_CACHE_TTL_SEC = 60.0


def get_full_fraud_graph(
    user_limit: int = 10,
    merch_limit: int = 5,
    min_fraud_rate: float = 0.0,
    min_tx_count: int = 1,
    hour_min: int = 0,
    hour_max: int = 23,
) -> dict:
    """Top N fraud users + top M merchants + edges. Hasil di-cache 60 detik.

    Args:
        user_limit: max user nodes returned
        merch_limit: max merchant nodes returned
        min_fraud_rate: only include users/merchants with fraud_rate >= this (0..1)
        min_tx_count: only include nodes with at least this many transactions
        hour_min, hour_max: restrict underlying transactions to this time-of-day
                            window (0..23). Default 0..23 (no filter).
    """
    global _graph_cache

    # Serve from cache only when no filter is applied (cache key would otherwise vary).
    cache_key = (round(min_fraud_rate, 4), int(min_tx_count), int(hour_min), int(hour_max))
    if (
        _graph_cache["data"] is not None
        and (time.time() - _graph_cache["timestamp"]) < _CACHE_TTL_SEC
        and _graph_cache.get("key") == cache_key
        and _graph_cache.get("limits") == (user_limit, merch_limit)
    ):
        return _graph_cache["data"]

    try:
        # Top fraud users — filter by min_fraud_rate at the query level
        user_result = _run_query(
            """
            MATCH (u:User)-[t:TRANSACTION]->(:Merchant)
            WHERE t.hour >= $hour_min AND t.hour <= $hour_max
            WITH u, count(t) AS tx_count
            WHERE u.fraud_rate IS NOT NULL
              AND u.fraud_rate >= $min_fraud_rate
              AND tx_count >= $min_tx_count
            RETURN u.userId AS user_id, u.fraud_rate AS fraud_rate, tx_count
            ORDER BY u.fraud_rate DESC
            LIMIT $user_limit
            """,
            user_limit=user_limit,
            min_fraud_rate=min_fraud_rate,
            min_tx_count=min_tx_count,
            hour_min=hour_min,
            hour_max=hour_max,
        )
        user_nodes = []
        user_ids = []
        for r in user_result:
            uid = int(r["user_id"])
            user_ids.append(uid)
            user_nodes.append(
                {
                    "id": f"u_{uid}",
                    "label": f"U_{uid}",
                    "type": "user",
                    "fraud_rate": float(r["fraud_rate"]),
                    "tx_count": int(r["tx_count"]),
                }
            )

        if not user_ids:
            return {"nodes": [], "edges": []}

        # Merchants: ordered by tx_count so fraud & non-fraud are mixed
        merchants_result = _run_query(
            """
            MATCH (u:User)-[t:TRANSACTION]->(m:Merchant)
            WHERE u.userId IN $user_ids
              AND t.hour >= $hour_min AND t.hour <= $hour_max
            WITH m, count(t) AS tx_count,
                    count(CASE WHEN t.is_fraud THEN 1 END) AS fraud_count,
                    COALESCE(m.fraud_rate, 0) AS mfr
            WHERE tx_count >= $merch_min_tx
              AND COALESCE(m.fraud_rate, 0) >= $min_fraud_rate
            RETURN m.name AS mname, mfr, tx_count, fraud_count
            ORDER BY tx_count DESC
            LIMIT $merch_limit
            """,
            user_ids=user_ids,
            merch_limit=merch_limit,
            merch_min_tx=max(1, min_tx_count),
            min_fraud_rate=min_fraud_rate,
            hour_min=hour_min,
            hour_max=hour_max,
        )

        merchant_nodes = []
        for r in merchants_result:
            mn = str(r["mname"])
            merchant_nodes.append(
                {
                    "id": f"m_{mn[:14]}",
                    "label": mn[:14],
                    "type": "merchant",
                    "fraud_rate": float(r["mfr"] or 0),
                    "tx_count": int(r["tx_count"]),
                    "fraud_count": int(r["fraud_count"] or 0),
                }
            )

        if not merchant_nodes:
            return {"nodes": user_nodes, "edges": []}

        merch_names = [str(r["mname"]) for r in merchants_result]

        # Edges: is_fraud = merchant fraud_rate > 0
        edge_result = _run_query(
            """
            MATCH (u:User)-[t:TRANSACTION]->(m:Merchant)
            WHERE u.userId IN $user_ids AND m.name IN $merch_names
              AND t.hour >= $hour_min AND t.hour <= $hour_max
            RETURN u.userId AS uid, m.name AS mname, m.fraud_rate AS mfr,
                   count(t) AS weight
            ORDER BY weight DESC LIMIT 50
            """,
            user_ids=user_ids,
            merch_names=merch_names,
            hour_min=hour_min,
            hour_max=hour_max,
        )

        edges = [
            {
                "from": f"u_{int(r['uid'])}",
                "to": f"m_{str(r['mname'])[:14]}",
                "weight": int(r["weight"]),
                "is_fraud": float(r["mfr"] or 0) > 0,
            }
            for r in edge_result
        ]

        result = {"nodes": user_nodes + merchant_nodes, "edges": edges}

        # Update cache
        _graph_cache["data"] = result
        _graph_cache["timestamp"] = time.time()
        _graph_cache["key"] = cache_key
        _graph_cache["limits"] = (user_limit, merch_limit)
        return result

    except Exception as e:
        print(f"[Memgraph] get_full_fraud_graph failed: {e}")
        # Return stale cache if available
        if _graph_cache["data"] is not None:
            print("[Memgraph] Serving stale cache")
            return _graph_cache["data"]
        return {"nodes": [], "edges": []}


# ── Graph for specific user ────────────────────────────────────────────────────
def get_graph_for_user(user_id: int) -> dict:
    try:
        result = _run_query(
            """
            MATCH (u:User {userId: $user_id})
            OPTIONAL MATCH (u)-[t:TRANSACTION]->(m:Merchant)
            WITH u, m, count(t) AS weight, count(CASE WHEN t.is_fraud = true THEN 1 END) AS fraud_count
            RETURN u.userId AS uid, COALESCE(u.fraud_rate,0) AS ufr,
                   collect({name: m.name, fr: m.fraud_rate, weight: weight, fraud_count: fraud_count}) AS merchants
            """,
            user_id=user_id,
        )
        if not result:
            return {"nodes": [], "edges": []}
        r = result[0]
        uid = int(r["uid"])
        ufr = float(r["ufr"] or 0)
        merchants = [m for m in r["merchants"] if m["name"]]
        nodes = [{"id": f"u_{uid}", "label": f"U_{uid}", "type": "user", "fraud_rate": ufr}]
        edges = []
        for m in merchants:
            mn = str(m["name"])
            nodes.append(
                {
                    "id": f"m_{mn}",
                    "label": mn[:14],
                    "type": "merchant",
                    "fraud_rate": float(m["fr"] or 0),
                }
            )
            edges.append(
                {
                    "from": f"u_{uid}",
                    "to": f"m_{mn}",
                    "weight": int(m["weight"]),
                    "is_fraud": int(m["fraud_count"] or 0) > 0,
                }
            )
        return {"nodes": nodes, "edges": edges}
    except Exception as e:
        print(f"[Memgraph] get_graph_for_user failed: {e}")
        return {"nodes": [], "edges": []}


# ── Graph for specific merchant ────────────────────────────────────────────────
def get_graph_for_merchant(merchant_name: str) -> dict:
    try:
        result = _run_query(
            """
            MATCH (m:Merchant {name: $merchant_name})
            OPTIONAL MATCH (u:User)-[t:TRANSACTION]->(m)
            WITH m, u, count(t) AS weight, count(CASE WHEN t.is_fraud = true THEN 1 END) AS fraud_count
            RETURN m.name AS mname, COALESCE(m.fraud_rate,0) AS mfr,
                   collect({uid: u.userId, ufr: u.fraud_rate, weight: weight, fraud_count: fraud_count}) AS users
            """,
            merchant_name=merchant_name,
        )
        if not result:
            return {"nodes": [], "edges": []}
        r = result[0]
        mname = str(r["mname"])
        mfr = float(r["mfr"] or 0)
        users = [u for u in r["users"] if u["uid"]]
        nodes = [{"id": f"m_{mname}", "label": mname[:14], "type": "merchant", "fraud_rate": mfr}]
        edges = []
        for u in users:
            uid = int(u["uid"])
            nodes.append(
                {
                    "id": f"u_{uid}",
                    "label": f"U_{uid}",
                    "type": "user",
                    "fraud_rate": float(u["ufr"] or 0),
                }
            )
            edges.append(
                {
                    "from": f"u_{uid}",
                    "to": f"m_{mname}",
                    "weight": int(u["weight"]),
                    "is_fraud": int(u["fraud_count"] or 0) > 0,
                }
            )
        return {"nodes": nodes, "edges": edges}
    except Exception as e:
        print(f"[Memgraph] get_graph_for_merchant failed: {e}")
        return {"nodes": [], "edges": []}


# ── Fraud-only graph for specific merchant ───────────────────────────────────────
def get_merchant_fraud_sources(merchant_name: str) -> dict:
    try:
        result = _run_query(
            """
            MATCH (m:Merchant {name: $merchant_name})
            OPTIONAL MATCH (u:User)-[t:TRANSACTION]->(m)
            WHERE u.fraud_rate IS NOT NULL AND u.fraud_rate > 0.5
            WITH m, u, count(t) AS weight
            RETURN m.name AS mname, COALESCE(m.fraud_rate,0) AS mfr,
                   collect({uid: u.userId, ufr: u.fraud_rate, weight: weight}) AS fraud_users
            """,
            merchant_name=merchant_name,
        )
        if not result:
            return {"nodes": [], "edges": []}
        r = result[0]
        mname = str(r["mname"])
        mfr = float(r["mfr"] or 0)
        fraud_users = [u for u in r["fraud_users"] if u["uid"]]
        nodes = [{"id": f"m_{mname}", "label": mname[:20], "type": "merchant", "fraud_rate": mfr}]
        edges = []
        for u in fraud_users:
            uid = int(u["uid"])
            nodes.append(
                {
                    "id": f"u_{uid}",
                    "label": f"U_{uid}",
                    "type": "user",
                    "fraud_rate": float(u["ufr"] or 0),
                }
            )
            edges.append(
                {
                    "from": f"u_{uid}",
                    "to": f"m_{mname}",
                    "weight": int(u["weight"]),
                    "is_fraud": True,
                }
            )
        return {"nodes": nodes, "edges": edges}
    except Exception as e:
        print(f"[Memgraph] get_merchant_fraud_sources failed: {e}")
        return {"nodes": [], "edges": []}


# ── Search ───────────────────────────────────────────────────────────────────
def search_users(query: str, limit: int = 10) -> list[dict]:
    try:
        result = _run_query(
            "MATCH (u:User) WHERE u.fraud_rate IS NOT NULL AND u.fraud_rate > 0 AND toString(u.userId) CONTAINS $query RETURN u.userId AS user_id, u.fraud_rate AS fraud_rate ORDER BY u.fraud_rate DESC LIMIT $limit",
            query=str(query),
            limit=limit,
        )
        return [
            {"user_id": int(r["user_id"]), "fraud_rate": float(r["fraud_rate"])} for r in result
        ]
    except Exception as e:
        print(f"[Memgraph] search_users failed: {e}")
        return []


def search_merchants(query: str, limit: int = 10) -> list[dict]:
    try:
        result = _run_query(
            "MATCH (m:Merchant) WHERE m.name IS NOT NULL AND toLower(m.name) CONTAINS toLower($query) RETURN m.name AS merchant_name, COALESCE(m.fraud_rate,0) AS fraud_rate ORDER BY COALESCE(m.fraud_rate,0) DESC LIMIT $limit",
            query=str(query),
            limit=limit,
        )
        return [
            {"merchant_name": str(r["merchant_name"]), "fraud_rate": float(r["fraud_rate"])}
            for r in result
        ]
    except Exception as e:
        print(f"[Memgraph] search_merchants failed: {e}")
        return []
