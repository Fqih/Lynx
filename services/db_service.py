"""services/db_service.py — All PostgreSQL operations via psycopg2."""

import math
import os
import time
from datetime import datetime, date, timedelta
from contextlib import contextmanager
from typing import Generator

from psycopg2 import pool
from dotenv import load_dotenv

load_dotenv()

_connection_pool: pool.ThreadedConnectionPool | None = None

# Burst-friendly pool sizing.
# The /submit background pipeline does ~5 sequential DB round-trips per
# request (get_transaction → get_merchant_tx_history → get_user_fraud_rate
# → update_analysis → mark_notified). With Azure PG round-trip latency
# 200-700ms, 10-20 concurrent demo submits can saturate a maxconn=10 pool
# and 500 the next synchronous insert. Bumped to 50 to absorb bursts
# from the demo form (which the user can hammer at ~1 click / second).
# Override with POSTGRES_POOL_MAXCONN if a deployment needs a different
# ceiling.
_POOL_MAXCONN = int(os.getenv("POSTGRES_POOL_MAXCONN", "50"))

# When getconn would raise PoolError, retry with a brief sleep instead of
# 500-ing the request immediately. The pool itself doesn't queue — it
# raises as soon as maxconn are checked out. Waiting up to _GETCONN_WAIT_S
# absorbs normal bursts; a real leak still surfaces as a clear PoolError.
_GETCONN_WAIT_S = float(os.getenv("POSTGRES_GETCONN_WAIT_S", "2.0"))
_GETCONN_POLL_S = 0.05


def _get_pool() -> pool.ThreadedConnectionPool:
    global _connection_pool
    if _connection_pool is None:
        # Semua credential dari environment variable — tidak ada fallback
        host = os.getenv("POSTGRES_HOST")
        port = int(os.getenv("POSTGRES_PORT", "5432"))
        user = os.getenv("POSTGRES_USER")
        password = os.getenv("POSTGRES_PASSWORD")
        database = os.getenv("POSTGRES_DB", "postgres")
        if not host or not user or not password:
            raise EnvironmentError(
                "POSTGRES_HOST, POSTGRES_USER, POSTGRES_PASSWORD harus ada di environment variable"
            )
        _connection_pool = pool.ThreadedConnectionPool(
            minconn=1,
            maxconn=_POOL_MAXCONN,
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
        )
    return _connection_pool


def _getconn_with_retry(p):
    """getconn() that waits briefly instead of raising PoolError immediately.

    `ThreadedConnectionPool.getconn` raises as soon as maxconn connections
    are checked out — it doesn't queue. Under bursty demo-submit traffic
    this turns a 200ms wait into a 500 error. Poll with a small sleep for
    up to _GETCONN_WAIT_S before giving up so the *next* free connection
    is reused by the next request.
    """
    deadline = time.monotonic() + _GETCONN_WAIT_S
    while True:
        try:
            return p.getconn()
        except pool.PoolError:
            if time.monotonic() >= deadline:
                print(
                    f"[db_service] PoolError: all {_POOL_MAXCONN} connections "
                    f"busy after {_GETCONN_WAIT_S:.1f}s wait — likely a leak"
                )
                raise
            time.sleep(_GETCONN_POLL_S)


@contextmanager
def get_conn() -> Generator:
    p = _get_pool()
    conn = _getconn_with_retry(p)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        p.putconn(conn)


# ── Transaction Log ────────────────────────────────────────────────────────────


def insert_log(tx_data: dict) -> int:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO log_current (
                    user_id, merchant_name, amount_log, time_delta_log,
                    hour, day_of_week, is_weekend, mcc, zip,
                    is_online, use_chip, is_swipe, has_error,
                    user_tx_count, merchant_fraud_rate
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                RETURNING log_id
                """,
                (
                    tx_data["user_id"],
                    tx_data["merchant_name"],
                    tx_data.get("amount_log"),
                    tx_data.get("time_delta_log"),
                    tx_data.get("hour"),
                    tx_data.get("day_of_week"),
                    tx_data.get("is_weekend"),
                    tx_data.get("mcc"),
                    tx_data.get("zip"),
                    tx_data.get("is_online", 0),
                    tx_data.get("use_chip", 0),
                    tx_data.get("is_swipe", 0),
                    tx_data.get("has_error", 0),
                    tx_data.get("user_tx_count", 0),
                    tx_data.get("merchant_fraud_rate", 0.0),
                ),
            )
            return int(cur.fetchone()[0])


def _jsonable(obj):
    """Recursively convert datetime / Decimal / set / etc. to JSON-safe values.

    `psycopg2.extras.Json` uses the stdlib json encoder which only knows
    about primitive types — anything else (datetime.datetime, datetime.date,
    Decimal, set, namedtuple, custom classes) raises TypeError. This walks
    the structure once and replaces unsupported leaves with strings/floats/
    lists/dicts.
    """
    import datetime as _dt
    from decimal import Decimal

    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (_dt.datetime, _dt.date, _dt.time)):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in obj]
    # Last resort: stringify rather than crash the JSONB insert.
    return str(obj)


def update_analysis(
    log_id: int,
    prediction_label: str,
    confidence_score: float,
    risk_level: str,
    ai_explanation: str,
    *,
    saliency: dict | None = None,
    attention: dict | None = None,
    agent_trace: dict | None = None,
    inference_duration_ms: float | None = None,
) -> None:
    """Persist analysis result on log_current row.

    The 3 JSONB fields default to NULL when not provided — keep callers
    backward-compatible. `inference_duration_ms` is captured by the BG
    pipeline (`_do_inference`) so the monitoring area can show the avg
    + Cepat/Lambat breakdown from the DB even when Prometheus is
    unreachable. None on submit-time updates (e.g. legacy callers) just
    leaves the column unchanged.
    """
    # psycopg2 needs a JSON adapter; use the registered one via Jsonb.
    from psycopg2.extras import Json as _Json

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE log_current
                SET prediction_label     = %s,
                    confidence_score     = %s,
                    risk_level           = %s,
                    ai_explanation       = %s,
                    saliency_json        = %s,
                    attention_json       = %s,
                    agent_trace_json     = %s,
                    inference_duration_ms = COALESCE(%s, inference_duration_ms),
                    is_notified          = TRUE
                WHERE log_id = %s
                """,
                (
                    prediction_label,
                    confidence_score,
                    risk_level,
                    ai_explanation,
                    _Json(_jsonable(saliency)) if saliency is not None else None,
                    _Json(_jsonable(attention)) if attention is not None else None,
                    _Json(_jsonable(agent_trace)) if agent_trace is not None else None,
                    inference_duration_ms,
                    log_id,
                ),
            )


def get_transaction(log_id: int) -> dict | None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT log_id, user_id, merchant_name, amount_log, time_delta_log,
                       hour, day_of_week, is_weekend, mcc, zip,
                       is_online, use_chip, is_swipe, has_error,
                       user_tx_count, merchant_fraud_rate,
                       prediction_label, confidence_score, risk_level,
                       ai_explanation, saliency_json, attention_json, agent_trace_json,
                       review_status, reviewed_by, reviewed_at,
                       is_notified, detected_at
                FROM log_current
                WHERE log_id = %s
                """,
                (log_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            cols = [
                "log_id",
                "user_id",
                "merchant_name",
                "amount_log",
                "time_delta_log",
                "hour",
                "day_of_week",
                "is_weekend",
                "mcc",
                "zip",
                "is_online",
                "use_chip",
                "is_swipe",
                "has_error",
                "user_tx_count",
                "merchant_fraud_rate",
                "prediction_label",
                "confidence_score",
                "risk_level",
                "ai_explanation",
                "saliency_json",
                "attention_json",
                "agent_trace_json",
                "review_status",
                "reviewed_by",
                "reviewed_at",
                "is_notified",
                "detected_at",
            ]
            out = dict(zip(cols, row))
            # psycopg2 returns JSONB as a Python dict already (when the column
            # was inserted via the Json adapter). For older rows where the
            # columns didn't exist, JSONB is None — coerce to {} so the UI
            # doesn't have to handle null/undefined.
            for k in ("saliency_json", "attention_json", "agent_trace_json"):
                if out.get(k) is None:
                    out[k] = {}
            return out


def get_sar_tx_meta(log_id: int) -> dict | None:
    """Fetch the structured fields the SAR PDF needs from `log_current`.

    Returns the subset of `get_transaction()` columns consumed by the
    FinCEN Form 109 PDF renderer (Parts I & II), plus `generated_at`
    synthesized from `detected_at`. Returns None when the log_id is not
    found.
    """
    tx = get_transaction(log_id)
    if tx is None:
        return None
    return {
        "log_id": tx.get("log_id"),
        "user_id": tx.get("user_id"),
        "merchant_name": tx.get("merchant_name"),
        "mcc": tx.get("mcc"),
        "amount_log": tx.get("amount_log"),
        "hour": tx.get("hour"),
        "is_online": tx.get("is_online"),
        "prediction_label": tx.get("prediction_label"),
        "confidence_score": tx.get("confidence_score"),
        "risk_level": tx.get("risk_level"),
        "review_status": tx.get("review_status"),
        "reviewed_by": tx.get("reviewed_by"),
        "detected_at": tx.get("detected_at"),
        "generated_at": tx.get("detected_at"),
    }


def get_unread_transactions() -> list[dict]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT log_id, user_id, merchant_name, prediction_label,
                       confidence_score, risk_level, detected_at
                FROM log_current
                WHERE is_notified = FALSE
                ORDER BY detected_at DESC
                """,
            )
            cols = [
                "log_id",
                "user_id",
                "merchant_name",
                "prediction_label",
                "confidence_score",
                "risk_level",
                "detected_at",
            ]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def get_all_transactions(page: int = 1, per_page: int = 100) -> tuple[list[dict], int]:
    """Return paginated transactions. Returns (rows, total_count)."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            # Count total
            cur.execute("SELECT COUNT(*) FROM log_current")
            total = int(cur.fetchone()[0])
            # Paginated fetch — order by log_id (guaranteed to exist)
            offset = (page - 1) * per_page
            cur.execute(
                """
                SELECT log_id, user_id, merchant_name, prediction_label,
                       confidence_score, risk_level, review_status,
                       is_notified, detected_at
                FROM log_current
                ORDER BY detected_at DESC
                LIMIT %s OFFSET %s
                """,
                (per_page, offset),
            )
            cols = [
                "log_id",
                "user_id",
                "merchant_name",
                "prediction_label",
                "confidence_score",
                "risk_level",
                "review_status",
                "is_notified",
                "detected_at",
            ]
            return [dict(zip(cols, row)) for row in cur.fetchall()], total


def mark_notified(log_id: int) -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE log_current SET is_notified = TRUE WHERE log_id = %s",
                (log_id,),
            )


# ── Review ─────────────────────────────────────────────────────────────────────


def update_review(log_id: int, status: str, reviewed_by: str = "finance") -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE log_current
                SET review_status = %s, reviewed_by = %s, reviewed_at = NOW()
                WHERE log_id = %s
                """,
                (status, reviewed_by, log_id),
            )


# ── Audit Trail ───────────────────────────────────────────────────────────────

_ALLOWED_RISK = {"low", "medium", "high"}
_ALLOWED_REVIEW = {"approved", "rejected"}
_ALLOWED_PRED = {"FRAUD", "NON-FRAUD"}


def get_audit_transactions(
    q: str | None = None,
    risk_level: str | None = None,
    prediction_label: str | None = None,
    review_status: str | None = None,
    reviewer: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    page: int = 1,
    per_page: int = 50,
) -> tuple[list[dict], int]:
    """Return (rows, total_matching) for audit-trail view.

    Always forces review_status IN ('approved','rejected') — `pending` rows
    belong on the dashboard, not here.
    """
    # Coerce/validate
    page = max(1, int(page))
    per_page = max(1, min(200, int(per_page)))
    offset = (page - 1) * per_page

    where: list[str] = ["review_status IN ('approved','rejected')"]
    params: list = []

    if risk_level and risk_level in _ALLOWED_RISK:
        where.append("risk_level = %s")
        params.append(risk_level)
    if prediction_label in _ALLOWED_PRED:
        where.append("prediction_label = %s")
        params.append(prediction_label)
    if review_status in _ALLOWED_REVIEW:
        where.append("review_status = %s")
        params.append(review_status)
    if reviewer:
        where.append("reviewed_by = %s")
        params.append(reviewer)

    if q:
        # Match against log_id (cast text), user_id, merchant_name
        like = f"%{q}%"
        where.append(
            "(CAST(log_id AS TEXT) ILIKE %s OR CAST(user_id AS TEXT) ILIKE %s OR merchant_name ILIKE %s)"
        )
        params.extend([like, like, like])

    if date_from:
        where.append("reviewed_at >= %s")
        params.append(date_from)
    if date_to:
        where.append("reviewed_at < (%s::date + INTERVAL '1 day')")
        params.append(date_to)

    where_sql = " AND ".join(where)

    sql_count = f"SELECT COUNT(*) FROM log_current WHERE {where_sql}"
    sql_rows = (
        f"SELECT log_id, user_id, merchant_name, amount_log, "
        f"prediction_label, confidence_score, risk_level, "
        f"review_status, reviewed_by, reviewed_at, ai_explanation "
        f"FROM log_current WHERE {where_sql} "
        f"ORDER BY reviewed_at DESC NULLS LAST, log_id DESC "
        f"LIMIT %s OFFSET %s"
    )

    import math

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql_count, params)
            total = cur.fetchone()[0]
            cur.execute(sql_rows, params + [per_page, offset])
            raw = cur.fetchall()
            cols = [d.name for d in cur.description]
            rows = [dict(zip(cols, r)) for r in raw]

    # Normalize: amount_log → amount (raw); datetime → isoformat
    for r in rows:
        if r.get("amount_log") is not None:
            r["amount"] = round(math.expm1(float(r["amount_log"])), 2)
        else:
            r["amount"] = 0.0
        if r.get("reviewed_at") is not None:
            r["reviewed_at"] = r["reviewed_at"].isoformat()
        if r.get("confidence_score") is not None:
            r["confidence_score"] = float(r["confidence_score"])
        # Strip the verbose field from list view — fetched separately by modal
        # (keep it; we already loaded it for free in this query)
    return rows, int(total)


def get_audit_reviewers() -> list[str]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT reviewed_by FROM log_current "
                "WHERE reviewed_by IS NOT NULL ORDER BY reviewed_by"
            )
            return [str(r[0]) for r in cur.fetchall()]


def get_user_history(user_id: int) -> list[dict]:
    """Ambil seluruh riwayat transaksi user dari log_current.

    `log_current` only stores `amount_log` (log1p-transformed). Convert it back
    to the raw dollar amount via expm1() so the dashboard can show real $X.XX.
    Without this step the panel rendered `exp(3.624608) ≈ $37.46` as `$3.62`.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT log_id, merchant_name, amount_log,
                       CASE WHEN prediction_label = 'FRAUD' THEN 1 ELSE 0 END AS is_fraud,
                       detected_at, risk_level, review_status
                FROM log_current
                WHERE user_id = %s
                ORDER BY detected_at DESC
                LIMIT 50
                """,
                (user_id,),
            )
            cols = [
                "log_id",
                "merchant_name",
                "amount_log",
                "is_fraud",
                "timestamp",
                "risk_level",
                "review_status",
            ]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]

    # amount_log → raw amount (round to cents for clean display)
    for r in rows:
        log_val = r.pop("amount_log", None)
        r["amount"] = round(math.expm1(float(log_val)), 2) if log_val is not None else 0.0
    return rows


def get_tx_count_by_user(user_id: int) -> int:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM transactions WHERE user_id = %s",
                (user_id,),
            )
            return int(cur.fetchone()[0])


def get_last_transaction_time(user_id: int) -> datetime | None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT MAX(timestamp) FROM transactions WHERE user_id = %s",
                (user_id,),
            )
            return cur.fetchone()[0]


def get_user_fraud_rate(user_id: int) -> tuple[float, str]:
    """Return (fraud_rate, source) for a user.

    `source` is one of:
      - "transactions"  → from the historical Kaggle table (millions of rows)
      - "log_current"   → demo submissions only (when user is brand new)
      - "empty"         → no history at all (returns rate 0.0)

    Combining both matters: a demo-only user_id (e.g. 210205) has no row in
    `transactions` and would otherwise always show 0.0%, which is misleading —
    it really means "no data" not "this user is safe".
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            # Historical
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                FROM transactions
                WHERE user_id = %s
                """,
                (user_id,),
            )
            row = cur.fetchone()
            hist_total = row[0] if row else 0
            hist_fraud = row[1] if row else 0

            # Demo submissions (log_current)
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE prediction_label = 'FRAUD') AS fraud_count
                FROM log_current
                WHERE user_id = %s
                """,
                (user_id,),
            )
            row = cur.fetchone()
            demo_total = row[0] if row else 0
            demo_fraud = row[1] if row else 0

    total = hist_total + demo_total
    if total == 0:
        return 0.0, "empty"
    rate = float(hist_fraud + demo_fraud) / float(total)
    # Prefer the richer source for the label
    source = "transactions" if hist_total >= demo_total else "log_current"
    return rate, source


def get_tx_detail_bundle(user_id: int) -> tuple[list[dict], float, str]:
    """Bundle for the transaction detail page: history + fraud rate + source.

    Runs both queries in a single Postgres connection round-trip.

    Returns (history, user_fraud_rate, fraud_rate_source).
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            # 1. User transaction history (last 50 from log_current)
            cur.execute(
                """
                SELECT log_id, merchant_name, amount_log,
                       CASE WHEN prediction_label = 'FRAUD' THEN 1 ELSE 0 END AS is_fraud,
                       detected_at, risk_level, review_status
                FROM log_current
                WHERE user_id = %s
                ORDER BY detected_at DESC
                LIMIT 50
                """,
                (user_id,),
            )
            hist_cols = [
                "log_id",
                "merchant_name",
                "amount_log",
                "is_fraud",
                "timestamp",
                "risk_level",
                "review_status",
            ]
            history = [dict(zip(hist_cols, row)) for row in cur.fetchall()]

            # 2. User fraud rate — combined transactions + log_current
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                FROM transactions
                WHERE user_id = %s
                """,
                (user_id,),
            )
            row = cur.fetchone()
            hist_total = row[0] if row else 0
            hist_fraud = row[1] if row else 0

            cur.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE prediction_label = 'FRAUD') AS fraud_count
                FROM log_current
                WHERE user_id = %s
                """,
                (user_id,),
            )
            row = cur.fetchone()
            demo_total = row[0] if row else 0
            demo_fraud = row[1] if row else 0

    total = hist_total + demo_total
    if total == 0:
        user_fraud_rate, source = 0.0, "empty"
    else:
        user_fraud_rate = float(hist_fraud + demo_fraud) / float(total)
        source = "transactions" if hist_total >= demo_total else "log_current"

    # Convert amount_log → raw $ (same logic as get_user_history)
    for r in history:
        log_val = r.pop("amount_log", None)
        r["amount"] = round(math.expm1(float(log_val)), 2) if log_val is not None else 0.0
    return history, user_fraud_rate, source


def get_merchant_fraud_rate(merchant_name: str) -> float:
    """Return fraud rate for a merchant based on their transaction history in PostgreSQL."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                FROM transactions
                WHERE merchant_name = %s
                """,
                (merchant_name,),
            )
            row = cur.fetchone()
            if not row or row[0] == 0:
                return 0.0
            return float(row[1]) / float(row[0])


def batch_fraud_rates_for_users(user_ids: list[int]) -> dict[int, float]:
    """Bulk fraud_rate lookup for many users in one query.

    Used by the Memgraph backfill (`populate_from_postgres_if_empty`) so
    each MERGE on a User node can SET the correct fraud_rate — calling
    `get_user_fraud_rate()` per-row would be 2N Postgres round-trips on
    a 100k-row backfill, this is one query.

    Returns {user_id: fraud_rate}. Users with no history map to 0.0 (the
    caller distinguishes "no data" from "safe" by checking existence).
    """
    if not user_ids:
        return {}
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id,
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                FROM transactions
                WHERE user_id = ANY(%s)
                GROUP BY user_id
                """,
                (list({int(u) for u in user_ids if u is not None}),),
            )
            out: dict[int, float] = {}
            for uid, total, fraud_count in cur.fetchall():
                t = int(total or 0)
                f = int(fraud_count or 0)
                out[int(uid)] = float(f) / float(t) if t else 0.0
            return out


def batch_fraud_rates_for_merchants(merchant_names: list[str]) -> dict[str, float]:
    """Bulk fraud_rate lookup for many merchants in one query.

    Mirror of `batch_fraud_rates_for_users` — same role, applied to
    Merchant nodes during the Memgraph backfill.
    """
    if not merchant_names:
        return {}
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT merchant_name,
                       COUNT(*) AS total,
                       COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                FROM transactions
                WHERE merchant_name = ANY(%s)
                GROUP BY merchant_name
                """,
                (list({str(m) for m in merchant_names if m}),),
            )
            out: dict[str, float] = {}
            for mname, total, fraud_count in cur.fetchall():
                t = int(total or 0)
                f = int(fraud_count or 0)
                out[str(mname)] = float(f) / float(t) if t else 0.0
            return out


def get_top_users_from_db(limit: int = 10) -> list[dict]:
    """Top-N users by fraud rate from `transactions` (Postgres fallback when
    Memgraph is empty). Mirrors `memgraph_service.get_top_users()` shape."""
    limit = max(1, min(100, int(limit)))
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id,
                       COUNT(*) AS tx_count,
                       COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                FROM transactions
                WHERE user_id IS NOT NULL
                GROUP BY user_id
                HAVING COUNT(*) >= 1
                ORDER BY fraud_count DESC, tx_count DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
    out = []
    for uid, tx_count, fraud_count in rows:
        out.append(
            {
                "user_id": int(uid),
                "fraud_rate": float(fraud_count) / float(tx_count) if tx_count else 0.0,
                "tx_count": int(tx_count),
                "fraud_count": int(fraud_count),
            }
        )
    return out


def get_top_merchants_from_db(limit: int = 10) -> list[dict]:
    """Top-N merchants by fraud rate from `transactions` (Postgres fallback)."""
    limit = max(1, min(100, int(limit)))
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT merchant_name,
                       COUNT(*) AS tx_count,
                       COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                FROM transactions
                WHERE merchant_name IS NOT NULL
                GROUP BY merchant_name
                HAVING COUNT(*) >= 1
                ORDER BY fraud_count DESC, tx_count DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
    out = []
    for mname, tx_count, fraud_count in rows:
        out.append(
            {
                "merchant_name": str(mname),
                "fraud_rate": float(fraud_count) / float(tx_count) if tx_count else 0.0,
                "tx_count": int(tx_count),
                "fraud_count": int(fraud_count),
            }
        )
    return out


def get_user_neighbors_from_db_summary(user_id: int, limit: int = 5) -> list[dict]:
    """Top merchants a user transacted with — Postgres fallback for Memgraph."""
    limit = max(1, min(20, int(limit)))
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT merchant_name,
                       COUNT(*) AS cnt,
                       COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_cnt
                FROM transactions
                WHERE user_id = %s
                GROUP BY merchant_name
                ORDER BY cnt DESC
                LIMIT %s
                """,
                (user_id, limit),
            )
            rows = cur.fetchall()
    out = []
    for mname, cnt, fraud_cnt in rows:
        out.append(
            {
                "merchant_name": str(mname),
                "count": int(cnt),
                "fraud_rate": float(fraud_cnt) / float(cnt) if cnt else 0.0,
            }
        )
    return out


def get_merchant_neighbors_from_db_summary(merchant_name: str, limit: int = 5) -> list[dict]:
    """Top users who transacted with a merchant — Postgres fallback."""
    limit = max(1, min(20, int(limit)))
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id,
                       COUNT(*) AS cnt,
                       COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_cnt
                FROM transactions
                WHERE merchant_name = %s
                GROUP BY user_id
                ORDER BY cnt DESC
                LIMIT %s
                """,
                (merchant_name, limit),
            )
            rows = cur.fetchall()
    out = []
    for uid, cnt, fraud_cnt in rows:
        out.append(
            {
                "user_id": int(uid),
                "count": int(cnt),
                "fraud_rate": float(fraud_cnt) / float(cnt) if cnt else 0.0,
            }
        )
    return out


def get_full_fraud_graph_from_db(
    user_limit: int = 10,
    merch_limit: int = 10,
    min_fraud_rate: float = 0.0,
    min_tx_count: int = 1,
    hour_min: int = 0,
    hour_max: int = 23,
) -> dict:
    """Full fraud graph from Postgres — Memgraph fallback when graph is empty.

    Returns the same {nodes, edges} shape as
    `memgraph_service.get_full_fraud_graph()` so the dashboard can render
    identically when Memgraph is down or freshly restored.

    Performance: uses a single CTE query that joins user + merchant + edge
    aggregates in one round trip. With 10M+ rows in `transactions` (MSc
    thesis dataset), this is the only way to keep the dashboard under 3s.

    Filters:
      - hour_min/hour_max (0..23): restrict to a time-of-day window. Without
        this filter the CTE scans the whole table; with it (e.g. 12..18) the
        planner uses idx_tx_hour to scan only ~25% of rows.
    """
    user_limit = max(1, min(100, int(user_limit)))
    merch_limit = max(1, min(100, int(merch_limit)))
    min_fraud_rate = max(0.0, min(1.0, float(min_fraud_rate)))
    min_tx_count = max(1, int(min_tx_count))
    hour_min = max(0, min(23, int(hour_min)))
    hour_max = max(0, min(23, int(hour_max)))
    if hour_min > hour_max:
        hour_min, hour_max = hour_max, hour_min

    with get_conn() as conn:
        with conn.cursor() as cur:
            # Pre-aggregate per user. When hour_min/hour_max are set, the
            # planner uses the hour index to scan only the relevant slice
            # — critical because the full table has 10M+ rows.
            cur.execute(
                """
                WITH filtered_tx AS (
                    SELECT user_id, merchant_name, is_fraud
                    FROM transactions
                    WHERE user_id IS NOT NULL
                      AND merchant_name IS NOT NULL
                      AND hour BETWEEN %s AND %s
                ),
                user_agg AS (
                    SELECT user_id,
                           COUNT(*) AS tx_count,
                           COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                    FROM filtered_tx
                    GROUP BY user_id
                    HAVING COUNT(*) >= %s
                    ORDER BY fraud_count DESC, tx_count DESC
                    LIMIT %s
                ),
                user_ids AS (
                    SELECT user_id FROM user_agg
                ),
                merch_agg AS (
                    SELECT t.merchant_name,
                           COUNT(*) AS tx_count,
                           COUNT(*) FILTER (WHERE t.is_fraud = 1) AS fraud_count
                    FROM filtered_tx t
                    JOIN user_ids u ON t.user_id = u.user_id
                    GROUP BY t.merchant_name
                    HAVING COUNT(*) >= %s
                    ORDER BY tx_count DESC
                    LIMIT %s
                ),
                edge_agg AS (
                    SELECT t.user_id, t.merchant_name, COUNT(*) AS cnt
                    FROM filtered_tx t
                    JOIN user_ids u ON t.user_id = u.user_id
                    WHERE t.merchant_name IN (SELECT merchant_name FROM merch_agg)
                    GROUP BY t.user_id, t.merchant_name
                    ORDER BY cnt DESC
                    LIMIT 50
                )
                SELECT
                    (SELECT json_agg(row_to_json(ua)) FROM user_agg ua) AS users,
                    (SELECT json_agg(row_to_json(ma)) FROM merch_agg ma) AS merchants,
                    (SELECT json_agg(row_to_json(ea)) FROM edge_agg ea) AS edges
                """,
                (hour_min, hour_max, min_tx_count, user_limit, max(1, min_tx_count), merch_limit),
            )
            row = cur.fetchone()
            user_rows = row[0] or [] if row else []
            merch_rows = row[1] or [] if row else []
            edge_rows = row[2] or [] if row else []

    user_nodes = []
    for u in user_rows:
        tx_count = int(u.get("tx_count", 0))
        fraud_count = int(u.get("fraud_count", 0))
        fr = float(fraud_count) / float(tx_count) if tx_count else 0.0
        if fr < min_fraud_rate:
            continue
        user_nodes.append(
            {
                "id": f"u_{u['user_id']}",
                "label": f"U_{u['user_id']}",
                "type": "user",
                "fraud_rate": fr,
                "tx_count": tx_count,
            }
        )

    merchant_nodes = []
    merch_names = []
    for m in merch_rows:
        tx_count = int(m.get("tx_count", 0))
        fraud_count = int(m.get("fraud_count", 0))
        fr = float(fraud_count) / float(tx_count) if tx_count else 0.0
        if fr < min_fraud_rate:
            continue
        merchant_nodes.append(
            {
                "id": f"m_{str(m['merchant_name'])[:14]}",
                "label": str(m["merchant_name"])[:14],
                "type": "merchant",
                "fraud_rate": fr,
                "tx_count": tx_count,
                "fraud_count": fraud_count,
            }
        )
        merch_names.append(m["merchant_name"])

    edges = []
    merch_fraud_lookup = {n["label"]: n["fraud_rate"] for n in merchant_nodes}
    for e in edge_rows:
        mname = str(e["merchant_name"])
        mname_short = mname[:14]
        mfr = merch_fraud_lookup.get(mname_short, 0.0)
        edges.append(
            {
                "from": f"u_{int(e['user_id'])}",
                "to": f"m_{mname_short}",
                "weight": int(e["cnt"]),
                "is_fraud": mfr > 0,
            }
        )

    return {"nodes": user_nodes + merchant_nodes, "edges": edges}


def get_full_fraud_graph_from_log_current(
    user_limit: int = 10,
    merch_limit: int = 10,
    min_fraud_rate: float = 0.0,
    min_tx_count: int = 1,
    hour_min: int = 0,
    hour_max: int = 23,
    days: int = 7,
) -> dict:
    """Default fraud graph from `log_current` (the demo log table).

    Used as the FAST default for the dashboard's "Graf Interaksi User &
    Merchant" panel. `log_current` holds recent demo submissions + analyzed
    transactions — typically <1000 rows — so the aggregate runs in <100ms
    regardless of how big `transactions` grows.

    Filters supported (applied at SQL level):
      - user_limit / merch_limit: top-N users and merchants by fraud count
      - min_fraud_rate: drop nodes with fraud_rate < threshold
      - min_tx_count: drop nodes with fewer than this many transactions
      - hour_min / hour_max (0..23): time-of-day window
      - days: only consider rows from the last N days (default 7)

    When the dashboard applies rich filters (status, risk_level, etc.) the
    route falls back to `get_full_fraud_graph_from_db` instead.
    """
    user_limit = max(1, min(100, int(user_limit)))
    merch_limit = max(1, min(100, int(merch_limit)))
    min_fraud_rate = max(0.0, min(1.0, float(min_fraud_rate)))
    min_tx_count = max(1, int(min_tx_count))
    hour_min = max(0, min(23, int(hour_min)))
    hour_max = max(0, min(23, int(hour_max)))
    if hour_min > hour_max:
        hour_min, hour_max = hour_max, hour_min
    days = max(1, min(365, int(days)))

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH filtered AS (
                    SELECT lc.user_id,
                           lc.merchant_name,
                           CASE WHEN lc.prediction_label = 'FRAUD' THEN 1 ELSE 0 END AS is_fraud
                    FROM log_current lc
                    WHERE lc.user_id IS NOT NULL
                      AND lc.merchant_name IS NOT NULL
                      AND lc.detected_at >= NOW() - (%s || ' days')::interval
                      AND lc.hour BETWEEN %s AND %s
                ),
                user_agg AS (
                    SELECT user_id,
                           COUNT(*) AS tx_count,
                           SUM(is_fraud) AS fraud_count
                    FROM filtered
                    GROUP BY user_id
                    HAVING COUNT(*) >= %s
                    ORDER BY fraud_count DESC, tx_count DESC
                    LIMIT %s
                ),
                user_ids AS (
                    SELECT user_id FROM user_agg
                ),
                merch_agg AS (
                    SELECT f.merchant_name,
                           COUNT(*) AS tx_count,
                           SUM(f.is_fraud) AS fraud_count
                    FROM filtered f
                    JOIN user_ids u ON f.user_id = u.user_id
                    GROUP BY f.merchant_name
                    HAVING COUNT(*) >= %s
                    ORDER BY tx_count DESC
                    LIMIT %s
                ),
                edge_agg AS (
                    SELECT f.user_id, f.merchant_name, COUNT(*) AS cnt,
                           SUM(f.is_fraud) AS fraud_cnt
                    FROM filtered f
                    JOIN user_ids u ON f.user_id = u.user_id
                    WHERE f.merchant_name IN (SELECT merchant_name FROM merch_agg)
                    GROUP BY f.user_id, f.merchant_name
                    ORDER BY cnt DESC
                    LIMIT 50
                )
                SELECT
                    (SELECT json_agg(row_to_json(ua)) FROM user_agg ua) AS users,
                    (SELECT json_agg(row_to_json(ma)) FROM merch_agg ma) AS merchants,
                    (SELECT json_agg(row_to_json(ea)) FROM edge_agg ea) AS edges
                """,
                (
                    days,
                    hour_min,
                    hour_max,
                    min_tx_count,
                    user_limit,
                    max(1, min_tx_count),
                    merch_limit,
                ),
            )
            row = cur.fetchone()
            user_rows = row[0] or [] if row else []
            merch_rows = row[1] or [] if row else []
            edge_rows = row[2] or [] if row else []

    user_nodes = []
    for u in user_rows:
        tx_count = int(u.get("tx_count", 0))
        fraud_count = int(u.get("fraud_count") or 0)
        fr = float(fraud_count) / float(tx_count) if tx_count else 0.0
        if fr < min_fraud_rate:
            continue
        user_nodes.append(
            {
                "id": f"u_{u['user_id']}",
                "label": f"U_{u['user_id']}",
                "type": "user",
                "fraud_rate": fr,
                "tx_count": tx_count,
            }
        )

    merchant_nodes = []
    merch_fraud_lookup = {}
    for m in merch_rows:
        tx_count = int(m.get("tx_count", 0))
        fraud_count = int(m.get("fraud_count") or 0)
        fr = float(fraud_count) / float(tx_count) if tx_count else 0.0
        if fr < min_fraud_rate:
            continue
        mname = str(m["merchant_name"])
        mname_short = mname[:14]
        merchant_nodes.append(
            {
                "id": f"m_{mname_short}",
                "label": mname_short,
                "type": "merchant",
                "fraud_rate": fr,
                "tx_count": tx_count,
                "fraud_count": fraud_count,
            }
        )
        merch_fraud_lookup[mname_short] = fr

    edges = []
    for e in edge_rows:
        mname = str(e["merchant_name"])
        mname_short = mname[:14]
        mfr = merch_fraud_lookup.get(mname_short, 0.0)
        edges.append(
            {
                "from": f"u_{int(e['user_id'])}",
                "to": f"m_{mname_short}",
                "weight": int(e["cnt"]),
                "is_fraud": mfr > 0,
            }
        )

    return {"nodes": user_nodes + merchant_nodes, "edges": edges}


def get_merchant_tx_history(merchant_name: str, limit: int = 20) -> list[dict]:
    """Get recent transactions for a merchant, used for merchant LLM analysis."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT log_id, user_id, amount, hour, is_online, is_fraud,
                       prediction_label, review_status, timestamp
                FROM transactions
                WHERE merchant_name = %s
                ORDER BY timestamp DESC
                LIMIT %s
                """,
                (merchant_name, limit),
            )
            cols = [
                "log_id",
                "user_id",
                "amount",
                "hour",
                "is_online",
                "is_fraud",
                "prediction_label",
                "review_status",
                "timestamp",
            ]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def get_user_tx_history(user_id: int, limit: int = 20) -> list[dict]:
    """Get recent transactions for a user. Sourced from `log_current` (the demo
    log) so it matches what the dashboard graph is built from."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT log_id, user_id, merchant_name, amount, hour,
                       is_online, is_fraud, prediction_label, review_status,
                       timestamp
                FROM log_current
                WHERE user_id = %s
                ORDER BY timestamp DESC
                LIMIT %s
                """,
                (user_id, limit),
            )
            cols = [
                "log_id",
                "user_id",
                "merchant_name",
                "amount",
                "hour",
                "is_online",
                "is_fraud",
                "prediction_label",
                "review_status",
                "timestamp",
            ]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def get_user_graph_from_db(user_id: int, limit_merchants: int = 15) -> dict:
    """Build a {nodes, edges} graph for a single user from Postgres.

    Mirrors the shape of `memgraph_service.get_graph_for_user` so the dashboard
    can render the same visual when Memgraph is empty / freshly-restored.

    - Centre node: the user (with their overall fraud rate from `transactions`).
    - Surrounding nodes: the top-N merchants they have transacted with
      (from `log_current` + `transactions`).
    - Edges: weight = how many txns between the user and that merchant.

    Performance: single CTE that computes user fraud rate + per-merchant
    aggregates in ONE round trip. The previous version did 5 separate
    cursors (one for each sub-aggregate), which on a 10M-row `transactions`
    table took 5-8 seconds per request. With the CTE + indexes the same
    query returns in <300ms.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH user_agg AS (
                    SELECT
                        COUNT(*) AS total,
                        COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                    FROM transactions WHERE user_id = %s
                ),
                demo_agg AS (
                    SELECT
                        COUNT(*) AS total,
                        COUNT(*) FILTER (WHERE prediction_label = 'FRAUD') AS fraud_count
                    FROM log_current WHERE user_id = %s
                ),
                hist_merch AS (
                    SELECT merchant_name,
                           COUNT(*) AS tx_count,
                           COUNT(*) FILTER (WHERE is_fraud = 1) AS fraud_count
                    FROM transactions WHERE user_id = %s
                    GROUP BY merchant_name
                ),
                demo_merch AS (
                    SELECT merchant_name,
                           COUNT(*) AS tx_count,
                           COUNT(*) FILTER (WHERE prediction_label = 'FRAUD') AS fraud_count
                    FROM log_current WHERE user_id = %s
                    GROUP BY merchant_name
                ),
                merged AS (
                    SELECT
                        COALESCE(h.merchant_name, d.merchant_name) AS merchant_name,
                        COALESCE(h.tx_count, 0) + COALESCE(d.tx_count, 0) AS total_tx,
                        COALESCE(h.fraud_count, 0) + COALESCE(d.fraud_count, 0) AS fraud_tx
                    FROM hist_merch h
                    FULL OUTER JOIN demo_merch d ON h.merchant_name = d.merchant_name
                ),
                merch_fraud_rate AS (
                    SELECT merchant_name,
                           (COUNT(*) FILTER (WHERE is_fraud = 1))::float
                             / NULLIF(COUNT(*), 0) AS mfr
                    FROM transactions
                    WHERE merchant_name IN (SELECT merchant_name FROM merged)
                    GROUP BY merchant_name
                )
                SELECT
                    (SELECT json_agg(row_to_json(u))
                     FROM (SELECT total, fraud_count FROM user_agg) u) AS user_stats,
                    (SELECT json_agg(row_to_json(d))
                     FROM (SELECT total, fraud_count FROM demo_agg) d) AS demo_stats,
                    (SELECT json_agg(row_to_json(m)) FROM merged m
                     ORDER BY m.total_tx DESC, m.merchant_name ASC
                     LIMIT %s) AS merchants,
                    (SELECT json_agg(row_to_json(mfr)) FROM merch_fraud_rate mfr) AS merch_rates
                """,
                (user_id, user_id, user_id, user_id, limit_merchants),
            )
            row = cur.fetchone()
            user_stats = (row[0] or [{}])[0] if row and row[0] else {}
            demo_stats = (row[1] or [{}])[0] if row and row[1] else {}
            merchant_rows = row[2] or [] if row else []
            merch_rate_rows = row[3] or [] if row else []

    user_total = int(user_stats.get("total", 0)) + int(demo_stats.get("total", 0))
    user_fraud = int(user_stats.get("fraud_count", 0)) + int(demo_stats.get("fraud_count", 0))
    user_fraud_rate = user_fraud / user_total if user_total else 0.0

    merch_rates = {m["merchant_name"]: float(m["mfr"] or 0.0) for m in merch_rate_rows}

    nodes = [
        {
            "id": f"u_{user_id}",
            "label": f"U_{user_id}",
            "type": "user",
            "fraud_rate": float(user_fraud_rate),
        }
    ]
    edges = []
    for m in merchant_rows:
        mname = str(m["merchant_name"])
        mname_short = mname[:14]
        tx_count = int(m["total_tx"])
        fraud_count = int(m["fraud_tx"])
        nodes.append(
            {
                "id": f"m_{mname_short}",
                "label": mname_short,
                "type": "merchant",
                "fraud_rate": merch_rates.get(mname, 0.0),
                "tx_count": tx_count,
                "fraud_count": fraud_count,
            }
        )
        edges.append(
            {
                "from": f"u_{user_id}",
                "to": f"m_{mname_short}",
                "weight": tx_count,
                "is_fraud": fraud_count > 0,
            }
        )

    return {"nodes": nodes, "edges": edges}


# ── Graph proxies (Postgres-only fallbacks for the Memgraph-using agent tools) ─
# These exist so the DeepSeek analyst agents have a stable data source when the
# in-memory Memgraph container is empty or freshly-restored. They mirror the
# output format of services/memgraph_service.get_bfs_neighbors() /
# get_degree_centrality() so the LLM prompt is interchangeable.


def get_user_neighbors_from_db(user_id: int, depth: int = 2) -> str:
    """BFS-style neighbor listing computed from log_current.

    For depth=1, lists merchants the user has transacted with.
    For depth=2, additionally lists OTHER users reachable through those
    merchants (a bipartite hop: user → merchant → user).

    Returns a human-readable string with the same `BFS (N-hop) Neighbor
    Analysis:` heading style the Memgraph path returns.
    """
    depth = max(1, min(int(depth), 3))  # clamp to 1..3
    with get_conn() as conn:
        with conn.cursor() as cur:
            if depth == 1:
                # Direct merchants only
                cur.execute(
                    """
                    SELECT merchant_name, COUNT(*) AS tx_count
                    FROM log_current
                    WHERE user_id = %s
                    GROUP BY merchant_name
                    ORDER BY tx_count DESC
                    LIMIT 15
                    """,
                    (user_id,),
                )
                rows = cur.fetchall()
                if not rows:
                    return "BFS (1-hop): Tidak ada neighbor ditemukan — user isolated."
                lines = ["BFS (1-hop) Neighbor Analysis:"]
                for merch, count in rows:
                    lines.append(f"  - Merchant_{merch} | hop=1 | paths={count}")
                return "\n".join(lines)
            else:
                # depth >= 2: include other users via shared merchants
                cur.execute(
                    """
                    WITH user_merchants AS (
                        SELECT DISTINCT merchant_name
                        FROM log_current
                        WHERE user_id = %s
                    ),
                    shared_users AS (
                        SELECT DISTINCT lc.user_id
                        FROM log_current lc
                        JOIN user_merchants um USING (merchant_name)
                        WHERE lc.user_id <> %s
                    )
                    SELECT lc.user_id AS neighbour_user_id,
                           COUNT(*)     AS path_count
                    FROM log_current lc
                    WHERE lc.user_id IN (SELECT user_id FROM shared_users)
                    GROUP BY lc.user_id
                    ORDER BY path_count DESC
                    LIMIT 15
                    """,
                    (user_id, user_id),
                )
                shared_rows = cur.fetchall()
                cur.execute(
                    """
                    SELECT merchant_name, COUNT(*) AS tx_count
                    FROM log_current
                    WHERE user_id = %s
                    GROUP BY merchant_name
                    ORDER BY tx_count DESC
                    LIMIT 15
                    """,
                    (user_id,),
                )
                direct_rows = cur.fetchall()
                if not shared_rows and not direct_rows:
                    return f"BFS ({depth}-hop): Tidak ada neighbor ditemukan — user isolated."
                lines = [f"BFS ({depth}-hop) Neighbor Analysis:"]
                for merch, count in direct_rows:
                    lines.append(f"  - Merchant_{merch} | hop=1 | paths={count}")
                for uid, count in shared_rows:
                    lines.append(f"  - User_{uid} | hop=2 | paths={count}")
                return "\n".join(lines)


def get_degree_centrality_from_db(user_id: int, merchant_name: str) -> str:
    """User + merchant degrees computed from log_current.

    Mirrors services/memgraph_service.get_degree_centrality()'s output
    format so the LLM prompt is interchangeable.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(DISTINCT merchant_name) FROM log_current WHERE user_id = %s",
                (user_id,),
            )
            user_deg = int((cur.fetchone() or [0])[0] or 0)
            cur.execute(
                "SELECT COUNT(DISTINCT user_id) FROM log_current WHERE merchant_name = %s",
                (merchant_name,),
            )
            merch_deg = int((cur.fetchone() or [0])[0] or 0)
            cur.execute(
                """
                SELECT COUNT(DISTINCT lc2.user_id)
                FROM log_current lc1
                JOIN log_current lc2 USING (merchant_name)
                WHERE lc1.user_id = %s AND lc2.user_id <> %s
                """,
                (user_id, user_id),
            )
            shared = int((cur.fetchone() or [0])[0] or 0)

    user_rank = "HIGH" if user_deg > 10 else "MEDIUM" if user_deg > 3 else "LOW"
    merch_rank = "HIGH" if merch_deg > 20 else "MEDIUM" if merch_deg > 5 else "LOW"
    return (
        "Degree Centrality Analysis:\n"
        f"  User_{user_id} | deg={user_deg} → DC={user_rank} | "
        f"Merchant '{merchant_name}' | deg={merch_deg} → DC={merch_rank} | "
        f"shared={shared}"
    )


# ── Overview Stats ─────────────────────────────────────────────────────────────


def count_log_current() -> int:
    """Total rows in log_current. Used by the boot sync gate in main.py to
    decide whether to backfill Memgraph (log_current→Memgraph) or rebuild
    log_current (Memgraph→log_current)."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM log_current")
            row = cur.fetchone()
            return int(row[0]) if row else 0


def truncate_log_current() -> int:
    """TRUNCATE log_current. Used by the admin "wipe & rebuild" endpoint
    after the user picks Memgraph as the new source of truth. Returns rows
    deleted (Postgres TRUNCATE returns 0 in psycopg2 — we re-count first)."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            before = count_log_current()
            # RESTART IDENTITY so future inserts get fresh log_ids.
            cur.execute("TRUNCATE TABLE log_current RESTART IDENTITY")
            conn.commit()
            return before


def get_overview_stats() -> dict:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE prediction_label = 'FRAUD')     AS fraud_count,
                    COUNT(*) FILTER (WHERE risk_level = 'medium')           AS medium_count,
                    COUNT(*) FILTER (WHERE review_status = 'pending')       AS pending_count,
                    COUNT(*)                                                 AS total_count,
                    COUNT(*) FILTER (WHERE prediction_label = 'NON-FRAUD')  AS non_fraud_count
                FROM log_current
                """,
            )
            row = cur.fetchone()
            return {
                "total_fraud": int(row[0] or 0),
                "total_medium": int(row[1] or 0),
                "total_pending": int(row[2] or 0),
                "total_tx": int(row[3] or 0),
                "total_non_fraud": int(row[4] or 0),
            }


def get_daily_fraud_counts(days: int = 7) -> list[dict]:
    """Fraud vs non-fraud per hari untuk N hari terakhir.

    FIX: variable loop diganti dari 'cur' ke 'current_date'
    supaya tidak shadowing psycopg2 cursor.
    """
    with get_conn() as conn:
        with conn.cursor() as db_cur:
            db_cur.execute(
                f"""
                SELECT DATE(detected_at) AS day,
                       COALESCE(COUNT(*) FILTER (WHERE prediction_label = 'FRAUD'), 0)     AS fraud,
                       COALESCE(COUNT(*) FILTER (WHERE prediction_label = 'NON-FRAUD'), 0) AS non_fraud
                FROM log_current
                WHERE detected_at >= NOW() - INTERVAL '{days} days'
                GROUP BY DATE(detected_at)
                ORDER BY day
                """,
            )
            result = [
                {"day": str(row[0]), "fraud": int(row[1]), "non_fraud": int(row[2])}
                for row in db_cur.fetchall()
            ]

    if not result:
        return []

    # Fill missing dates with 0 — FIX: loop variable adalah 'current_date'
    end_date = date.today()
    start_date = end_date - timedelta(days=days - 1)
    date_map = {r["day"]: r for r in result}

    rows = []
    current_date = start_date
    while current_date <= end_date:
        key = str(current_date)
        if key in date_map:
            rows.append(date_map[key])
        else:
            rows.append({"day": key, "fraud": 0, "non_fraud": 0})
        current_date += timedelta(days=1)

    return rows


def ensure_indexes() -> None:
    import time

    # Each statement runs serially — on a 5M+ row `log_current` or 10M+
    # `transactions` table a fresh CREATE INDEX can take minutes (esp. over
    # a remote DB like Azure Postgres). `IF NOT EXISTS` is fast ONLY when
    # the index already exists in pg_index. On the first boot after the
    # index was added to this function, the full B-tree build happens.
    # Logging per-statement timing lets the operator see which one stalls.
    _statements = [
        (
            "idx_log_detected_at",
            "CREATE INDEX IF NOT EXISTS idx_log_detected_at ON log_current(detected_at DESC)",
        ),
        (
            "idx_log_prediction",
            "CREATE INDEX IF NOT EXISTS idx_log_prediction  ON log_current(prediction_label)",
        ),
        (
            "idx_log_risk",
            "CREATE INDEX IF NOT EXISTS idx_log_risk        ON log_current(risk_level)",
        ),
        # Indexes that make the detail/Riwayat endpoint fast on large datasets:
        # - idx_log_user_detected: get_user_history() filter + ORDER BY
        # - idx_tx_user_fraud: get_user_fraud_rate() aggregate (index-only scan)
        # - idx_tx_user_count: get_tx_count_by_user / get_last_transaction_time
        # Without these, those queries full-scan `transactions` (~millions of rows).
        (
            "idx_log_user_detected",
            "CREATE INDEX IF NOT EXISTS idx_log_user_detected ON log_current(user_id, detected_at DESC)",
        ),
        # Hour index for get_full_fraud_graph_from_log_current(): the
        # default-view query filters log_current by hour_min..hour_max
        # in addition to detected_at. Without this the planner does a
        # bitmap heap scan after the detected_at index; with it the
        # hour filter is satisfied by the index alone.
        ("idx_log_hour", "CREATE INDEX IF NOT EXISTS idx_log_hour          ON log_current(hour)"),
        (
            "idx_tx_user_fraud",
            "CREATE INDEX IF NOT EXISTS idx_tx_user_fraud     ON transactions(user_id, is_fraud)",
        ),
        (
            "idx_tx_user_count",
            "CREATE INDEX IF NOT EXISTS idx_tx_user_count     ON transactions(user_id)",
        ),
        (
            "idx_tx_merchant_fraud",
            "CREATE INDEX IF NOT EXISTS idx_tx_merchant_fraud ON transactions(merchant_name, is_fraud)",
        ),
        # Hour index: get_full_fraud_graph_from_db() restricts the
        # 10M-row `transactions` table to hour_min..hour_max. Without
        # this index the planner must full-scan to filter by hour.
        ("idx_tx_hour", "CREATE INDEX IF NOT EXISTS idx_tx_hour           ON transactions(hour)"),
    ]
    print("[Lynx][schema] ensure_indexes: connecting + running 9 statements...")
    t_total = time.monotonic()
    with get_conn() as conn:
        with conn.cursor() as cur:
            for i, (name, ddl) in enumerate(_statements, 1):
                t0 = time.monotonic()
                cur.execute(ddl)
                dt = time.monotonic() - t0
                # 0.05 s means the index already existed (fast path) — print
                # the slow ones so the operator can spot the offender. < 1 s
                # is the warm-cache IF NOT EXISTS short-circuit.
                marker = " ⏳" if dt > 1.0 else (" ⚡" if dt < 0.1 else "")
                print(f"[Lynx][schema] [{i}/9] {name:25s} {dt:6.2f}s{marker}")
    print(f"[Lynx][schema] ensure_indexes done in {time.monotonic() - t_total:.1f}s")


# Column adds that endpoints depend on at request-time. These MUST run
# synchronously at boot — too risky to defer to the background path: if
# the bootstrap is still running when a user hits /api/monitoring/dashboard,
# `SELECT … inference_duration_ms` raises UndefinedColumn (500). ALTER TABLE
# ADD COLUMN IF NOT EXISTS is fast on a warm cache (~0.05s) so the boot
# cost is negligible.
_CRITICAL_ALTS = [
    "ALTER TABLE log_current ADD COLUMN IF NOT EXISTS saliency_json    JSONB NULL",
    "ALTER TABLE log_current ADD COLUMN IF NOT EXISTS attention_json   JSONB NULL",
    "ALTER TABLE log_current ADD COLUMN IF NOT EXISTS agent_trace_json JSONB NULL",
    # GAT inference wall-clock duration in milliseconds — captured at
    # /submit's BG pipeline (`_do_inference`) so the monitoring area
    # can show avg + Cepat/Lambat buckets even when Prometheus is
    # unreachable. NUMERIC(10,2) covers 0.00 — 99_999_999.99 ms.
    "ALTER TABLE log_current ADD COLUMN IF NOT EXISTS inference_duration_ms NUMERIC(10,2) NULL",
    # Hour-of-day column (0..23) derived from the raw TransactionDT
    # timestamp. The IEEE-CIS source has `hour` already; the index
    # CREATE statements in ensure_indexes() (idx_log_hour, idx_tx_hour)
    # assume it exists. If the live DB doesn't have it (older snapshot,
    # restored dump, etc.) CREATE INDEX fails with UndefinedColumn and
    # the whole schema bootstrap aborts — including ensure_reports_schema
    # which the SAR pipeline needs. Add COLUMN IF NOT EXISTS here so the
    # index DDL can succeed.
    "ALTER TABLE log_current  ADD COLUMN IF NOT EXISTS hour INTEGER NULL",
    "ALTER TABLE transactions ADD COLUMN IF NOT EXISTS hour INTEGER NULL",
]


def ensure_critical_columns() -> None:
    """Synchronously add columns that endpoints query at request-time.

    Distinct from ensure_indexes() which only runs CREATE INDEX (slow on
    large tables — minutes cold). Columns are cheap so they're safe to
    run inline at boot, but they're called by multiple endpoints
    (`/api/monitoring/dashboard`, `/api/transactions/{id}`, etc.) so a
    missing column = 500 for every request. Run this synchronously, in
    the foreground, before the HTTP server starts accepting requests.

    Idempotent: ALTER TABLE ADD COLUMN IF NOT EXISTS is a no-op when the
    column already exists.
    """
    import time

    t_total = time.monotonic()
    with get_conn() as conn:
        with conn.cursor() as cur:
            for ddl in _CRITICAL_ALTS:
                cur.execute(ddl)
    print(f"[Lynx][schema] ensure_critical_columns done in {time.monotonic() - t_total:.2f}s")


# ── AI request logs (LLM token / cost / latency persistence) ─────────────────


def ensure_ai_request_logs_schema() -> None:
    """Idempotently create the ai_request_logs table and its indexes.

    Called from main.py::lifespan so the table exists at boot.
    Mirrors the ensure_indexes() style — no migration framework.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS ai_request_logs (
                    log_id            BIGSERIAL PRIMARY KEY,
                    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    model             TEXT        NOT NULL,
                    caller            TEXT        NOT NULL,
                    log_current_id    BIGINT      NULL REFERENCES log_current(log_id) ON DELETE SET NULL,
                    prompt_tokens     INTEGER     NOT NULL DEFAULT 0,
                    completion_tokens INTEGER     NOT NULL DEFAULT 0,
                    total_tokens      INTEGER     NOT NULL DEFAULT 0,
                    cost_usd          NUMERIC(12,8) NOT NULL DEFAULT 0,
                    duration_ms       INTEGER     NOT NULL DEFAULT 0,
                    status            TEXT        NOT NULL,
                    error_message     TEXT        NULL,
                    request_id        TEXT        NULL
                )
            """)
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_ai_logs_created_at ON ai_request_logs(created_at DESC)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_ai_logs_model      ON ai_request_logs(model)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_ai_logs_status     ON ai_request_logs(status)"
            )


def insert_llm_request_log(
    *,
    model: str,
    caller: str,
    status: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cost_usd: float = 0.0,
    duration_ms: int = 0,
    log_current_id: int | None = None,
    error_message: str | None = None,
    request_id: str | None = None,
) -> int:
    """Persist one LLM call. Returns log_id.

    Raises on DB failure — callers must wrap (services/llm_service.py::_record
    does this so a Postgres outage cannot break an LLM response).
    """
    total = int(prompt_tokens) + int(completion_tokens)
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ai_request_logs (
                    model, caller, log_current_id,
                    prompt_tokens, completion_tokens, total_tokens,
                    cost_usd, duration_ms, status, error_message, request_id
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                RETURNING log_id
                """,
                (
                    model,
                    caller,
                    log_current_id,
                    int(prompt_tokens),
                    int(completion_tokens),
                    total,
                    float(cost_usd),
                    int(duration_ms),
                    status,
                    error_message,
                    request_id,
                ),
            )
            return int(cur.fetchone()[0])


def _empty_llm_usage_dict() -> dict:
    """Returned by get_llm_usage_from_db when the table is empty.

    Aggregate fields are None so the UI renders '—', matching today's behaviour
    when LLM usage was Prometheus-only.
    """
    return {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "cost_usd": None,
        "requests_total": None,
        "requests_success": None,
        "requests_error": None,
        "avg_latency_ms": None,
        "by_model": {},
    }


def get_llm_usage_from_db(days: int = 30) -> dict:
    """Aggregate LLM usage from ai_request_logs for the last N days.

    Returns the same shape used by the Prometheus path, plus a `by_model` block
    keyed by model name (e.g. 'deepseek-chat', 'deepseek-reasoner').
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    model,
                    COUNT(*)                                                        AS requests_total,
                    COUNT(*) FILTER (WHERE status = 'success')                      AS requests_success,
                    COUNT(*) FILTER (WHERE status = 'error')                        AS requests_error,
                    COALESCE(SUM(prompt_tokens), 0)                                 AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0)                             AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0)                                  AS total_tokens,
                    COALESCE(SUM(cost_usd), 0)                                      AS cost_usd,
                    COUNT(*) FILTER (WHERE status = 'success' AND duration_ms > 0)  AS latency_n,
                    COALESCE(
                        AVG(duration_ms) FILTER (WHERE status = 'success' AND duration_ms > 0),
                        0
                    )                                                                AS avg_duration_ms
                FROM ai_request_logs
                WHERE created_at >= NOW() - (%s || ' days')::INTERVAL
                GROUP BY model
                """,
                (int(days),),
            )
            rows = cur.fetchall()

    if not rows:
        return _empty_llm_usage_dict()

    by_model: dict[str, dict] = {}
    agg = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "requests_total": 0,
        "requests_success": 0,
        "requests_error": 0,
        "_latency_weighted_sum_ms": 0.0,
        "_latency_n": 0,
    }
    for model, rt, rs, re_, pt, ct, tt, cu, ln, avg_ms in rows:
        avg_ms_f = float(avg_ms or 0)
        by_model[model] = {
            "prompt_tokens": int(pt),
            "completion_tokens": int(ct),
            "total_tokens": int(tt),
            "cost_usd": round(float(cu), 6),
            "requests_total": int(rt),
            "requests_success": int(rs),
            "requests_error": int(re_),
            "avg_latency_ms": round(avg_ms_f, 2) if avg_ms_f > 0 else None,
        }
        agg["prompt_tokens"] += int(pt)
        agg["completion_tokens"] += int(ct)
        agg["total_tokens"] += int(tt)
        agg["cost_usd"] += float(cu)
        agg["requests_total"] += int(rt)
        agg["requests_success"] += int(rs)
        agg["requests_error"] += int(re_)
        agg["_latency_weighted_sum_ms"] += avg_ms_f * int(ln)
        agg["_latency_n"] += int(ln)

    avg_lat_ms = (
        agg["_latency_weighted_sum_ms"] / agg["_latency_n"] if agg["_latency_n"] > 0 else None
    )
    agg.pop("_latency_weighted_sum_ms")
    agg.pop("_latency_n")

    return {
        "prompt_tokens": agg["prompt_tokens"],
        "completion_tokens": agg["completion_tokens"],
        "total_tokens": agg["total_tokens"],
        "cost_usd": round(agg["cost_usd"], 6),
        "requests_total": agg["requests_total"],
        "requests_success": agg["requests_success"],
        "requests_error": agg["requests_error"],
        "avg_latency_ms": round(avg_lat_ms, 2) if avg_lat_ms is not None else None,
        "by_model": by_model,
    }


# ── Monitoring ─────────────────────────────────────────────────────────────────


def get_monitoring_from_db() -> dict:
    """Compute monitoring metrics langsung dari PostgreSQL."""
    stats = get_overview_stats()

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) FILTER (WHERE review_status = 'approved' AND prediction_label = 'FRAUD')     AS tp,
                    COUNT(*) FILTER (WHERE review_status = 'rejected' AND prediction_label = 'FRAUD')     AS fp,
                    COUNT(*) FILTER (WHERE review_status = 'approved' AND prediction_label = 'NON-FRAUD') AS fn,
                    COUNT(*) FILTER (WHERE review_status = 'rejected' AND prediction_label = 'NON-FRAUD') AS tn,
                    COUNT(*) AS total_reviewed
                FROM log_current
                WHERE review_status IN ('approved', 'rejected')
                """,
            )
            row = cur.fetchone()
            tp = int(row[0] or 0)
            fp = int(row[1] or 0)
            fn = int(row[2] or 0)
            tn = int(row[3] or 0)
            total_reviewed = int(row[4] or 0)

            cur.execute(
                """
                SELECT risk_level, COUNT(*) FROM log_current
                WHERE prediction_label IS NOT NULL
                GROUP BY risk_level
                """,
            )
            risk_counts = {r[0]: int(r[1]) for r in cur.fetchall()}

    total_pred = tp + fp + fn + tn
    accuracy = (tp + tn) / total_pred if total_pred > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "source": "database",
        "total_tx": stats["total_tx"],
        "total_fraud": stats["total_fraud"],
        "total_non_fraud": stats["total_non_fraud"],
        "total_medium": stats["total_medium"],
        "total_pending": stats["total_pending"],
        "prediction_distribution": {
            "fraud_high": risk_counts.get("high", 0),
            "fraud_medium": risk_counts.get("medium", 0),
            "non_fraud_low": risk_counts.get("low", 0),
        },
        "feedback_breakdown": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
        },
        "review_counts": {
            "approved": tp + fn,
            "rejected": fp + tn,
        },
        "total_reviewed": total_reviewed,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "latency_gat_avg_ms": None,
        "latency_llm_avg_s": None,
    }


# ── SAR reports (Suspicious Activity Report, FinCEN-style 8-section) ─────────


def ensure_reports_schema() -> None:
    """Idempotently create the `reports` table for SAR storage.

    One SAR per `log_current.log_id` (UNIQUE). Cascade delete so SARs
    disappear with their transaction.
    """
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS reports (
                    id                SERIAL PRIMARY KEY,
                    log_id            INTEGER NOT NULL REFERENCES log_current(log_id) ON DELETE CASCADE,
                    sar_json          JSONB   NOT NULL,
                    status            VARCHAR(20) NOT NULL DEFAULT 'completed',
                    error_message     TEXT,
                    generated_at      TIMESTAMP NOT NULL DEFAULT NOW(),
                    pdf_generated_at  TIMESTAMP,
                    UNIQUE(log_id)
                )
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS idx_reports_log_id ON reports(log_id)")


def insert_sar_report(
    *, log_id: int, sar: dict, status: str = "completed", error_message: str | None = None
) -> int:
    """Upsert a SAR row for `log_id`. Returns the report id.

    `sar` must be an 8-key dict matching the FinCEN-style contract.
    Wrapped in psycopg2 Json so JSONB stores it as JSON, not a string.
    """
    from psycopg2.extras import Json as _Json

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO reports (log_id, sar_json, status, error_message)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (log_id) DO UPDATE
                  SET sar_json      = EXCLUDED.sar_json,
                      status        = EXCLUDED.status,
                      error_message = EXCLUDED.error_message,
                      generated_at  = NOW()
                RETURNING id
                """,
                (log_id, _Json(sar), status, error_message),
            )
            row = cur.fetchone()
            return int(row[0]) if row else 0


def _row_to_sar_dict(row: tuple) -> dict:
    """Convert a `reports` SELECT row to a JSON-friendly dict."""
    import json as _json
    from datetime import datetime as _dt

    def _iso(v):
        if v is None:
            return None
        if isinstance(v, _dt):
            return v.isoformat()
        return str(v)  # already a string (some test mocks pass str)

    return {
        "id": row[0],
        "log_id": row[1],
        "sar": _json.loads(row[2]) if isinstance(row[2], (str, bytes)) else row[2],
        "status": row[3],
        "error_message": row[4],
        "generated_at": _iso(row[5]),
        "pdf_generated_at": _iso(row[6]),
    }


def get_sar_report_by_log_id(log_id: int) -> dict | None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, log_id, sar_json, status, error_message,
                       generated_at, pdf_generated_at
                FROM reports
                WHERE log_id = %s
                """,
                (log_id,),
            )
            row = cur.fetchone()
            return _row_to_sar_dict(row) if row else None


def get_sar_report_by_id(report_id: int) -> dict | None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, log_id, sar_json, status, error_message,
                       generated_at, pdf_generated_at
                FROM reports
                WHERE id = %s
                """,
                (report_id,),
            )
            row = cur.fetchone()
            return _row_to_sar_dict(row) if row else None


def mark_sar_pdf_generated(*, log_id: int) -> None:
    """Stamp `pdf_generated_at = NOW()` after a successful PDF export."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE reports
                SET pdf_generated_at = NOW()
                WHERE log_id = %s
                """,
                (log_id,),
            )
