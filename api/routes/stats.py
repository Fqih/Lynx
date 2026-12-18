"""api/routes/stats.py — Overview stats, fraud graph data, and graph filtering."""

from fastapi import APIRouter, HTTPException, Request

from services import db_service, memgraph_service
from api.routes.auth import COOKIE_NAME, SECRET_KEY, ALGORITHM
from jose import jwt, JWTError

router = APIRouter(prefix="/stats", tags=["stats"])


def _require_auth(request: Request) -> dict:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")


@router.get("/overview")
def get_overview(request: Request):
    """Return summary stats + daily fraud/non-fraud counts (last 7 days)."""
    _require_auth(request)

    stats = db_service.get_overview_stats()
    daily = db_service.get_daily_fraud_counts(days=7)

    return {
        "total_tx": stats["total_tx"],
        "total_fraud": stats["total_fraud"],
        "total_non_fraud": stats["total_non_fraud"],
        "total_medium": stats["total_medium"],
        "total_pending": stats["total_pending"],
        "chart_data": daily,
    }


@router.get("/graph/track/{user_id}")
def get_graph_track_user(request: Request, user_id: int, limit: int = 50):
    """Track user specific — semua transaksi dan merchant yang terhubung dengan user ini."""
    _require_auth(request)

    with db_service.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT user_id, fraud_rate FROM users WHERE user_id = %s", (user_id,))
            user_row = cur.fetchone()
            cur.execute(
                """
                SELECT t.merchant_name, t.amount, t.is_fraud, t.timestamp,
                       COALESCE(m.fraud_rate, 0) as mfr
                FROM transactions t
                LEFT JOIN merchants m ON t.merchant_name = m.merchant_name
                WHERE t.user_id = %s
                ORDER BY t.timestamp DESC
                LIMIT %s
            """,
                (user_id, limit),
            )
            tx_rows = cur.fetchall()

    user_node = {
        "id": f"u_{user_id}",
        "label": f"User_{user_id}",
        "type": "user",
        "fraud_rate": float(user_row[1]) if user_row else 0.0,
    }

    merchant_nodes = []
    edges = []
    seen_merchants = set()

    for r in tx_rows:
        mn = str(r[0])
        if mn not in seen_merchants:
            seen_merchants.add(mn)
            merchant_nodes.append(
                {
                    "id": f"m_{mn}",
                    "label": mn[:20],
                    "type": "merchant",
                    "fraud_rate": float(r[4]),
                    "amount": float(r[1]),
                    "is_fraud": bool(r[2]),
                }
            )
        ts = r[3]
        edges.append(
            {
                "from": f"u_{user_id}",
                "to": f"m_{mn}",
                "weight": 1,
                "is_fraud": bool(r[2]),
                "amount": float(r[1]),
                "timestamp": ts.isoformat() if ts else None,
            }
        )

    return {
        "nodes": [user_node] + merchant_nodes,
        "edges": edges,
        "user_info": {
            "user_id": user_id,
            "fraud_rate": float(user_row[1]) if user_row else 0.0,
            "total_transactions": len(tx_rows),
            "fraud_transactions": sum(1 for r in tx_rows if r[2]),
        },
    }


@router.get("/fraud-graph")
def get_fraud_graph(
    request: Request,
    limit: int = 10,
    min_fraud_rate: float = 0.0,
    min_tx_count: int = 1,
    hour_min: int | None = None,
    hour_max: int | None = None,
    days: int = 7,
    source: str = "log_current",
):
    """Full fraud graph for the dashboard.

    The user wants the DEFAULT view (no filters, just browsing) to be fast —
    "secara default nampilin semua graph dari log current". So:

      - Default (`source=log_current`, no filters active): read straight from
        Postgres `log_current` (last `days` days). Skips Memgraph entirely
        so a slow graph doesn't block the dashboard.
      - Filtered view (any of min_fraud_rate/min_tx_count/hour window is
        narrowed): use the full `transactions` history so the filter has the
        largest sample to draw from.
      - Memgraph is reserved for callers that explicitly pass
        `source=memgraph` (e.g. admin/debug endpoints) so a hung Memgraph
        container can never make the dashboard unresponsive again.

    Filters:
      - min_fraud_rate: only include nodes with fraud_rate >= this (0..1)
      - min_tx_count:   only include nodes with at least this many transactions
      - limit:          top-N users + top-N merchants (default 10)
      - hour_min/max:   restrict underlying transactions to a time-of-day window
                        (0..23). NULL/omitted means no time filter.
      - days:           for the log_current default view, how many days back
                        to look (default 7). Ignored when filters are active.
      - source:         "log_current" (default) or "memgraph".
    """
    _require_auth(request)
    # Clamp filter inputs to safe ranges so a stray query string can't OOM the DB.
    min_fraud_rate = max(0.0, min(1.0, float(min_fraud_rate)))
    min_tx_count = max(1, int(min_tx_count))
    limit = max(1, min(100, int(limit)))
    if hour_min is None:
        hour_min = 0
    if hour_max is None:
        hour_max = 23
    hour_min = max(0, min(23, int(hour_min)))
    hour_max = max(0, min(23, int(hour_max)))
    if hour_min > hour_max:
        hour_min, hour_max = hour_max, hour_min
    days = max(1, min(365, int(days)))

    # "Active filter" = anything that narrows the dataset beyond the default
    # log_current view. When active, prefer the full `transactions` history
    # so the filter has the largest possible sample to draw from.
    filters_active = min_fraud_rate > 0.0 or min_tx_count > 1 or hour_min > 0 or hour_max < 23

    # Explicit source=memgraph: respect the caller's choice (admin / debug).
    if source == "memgraph":
        graph = memgraph_service.get_full_fraud_graph(
            user_limit=limit,
            merch_limit=limit,
            min_fraud_rate=min_fraud_rate,
            min_tx_count=min_tx_count,
            hour_min=hour_min,
            hour_max=hour_max,
        )
        if graph.get("nodes"):
            return graph

    # Default (log_current) — go straight to Postgres without touching Memgraph.
    # This is the critical latency fix: a slow/hung Memgraph container can no
    # longer block the dashboard's first paint.
    if not filters_active:
        try:
            return db_service.get_full_fraud_graph_from_log_current(
                user_limit=limit,
                merch_limit=limit,
                min_fraud_rate=min_fraud_rate,
                min_tx_count=min_tx_count,
                hour_min=hour_min,
                hour_max=hour_max,
                days=days,
            )
        except Exception as e:
            print(f"[fraud-graph] log_current fallback failed: {e}")
            return {"nodes": [], "edges": []}

    # Filters active — use full history. Memgraph is faster when it has data,
    # so try it first, then fall back to Postgres `transactions`.
    try:
        graph = memgraph_service.get_full_fraud_graph(
            user_limit=limit,
            merch_limit=limit,
            min_fraud_rate=min_fraud_rate,
            min_tx_count=min_tx_count,
            hour_min=hour_min,
            hour_max=hour_max,
        )
        if graph.get("nodes"):
            return graph
    except Exception as e:
        print(f"[fraud-graph] Memgraph filter query failed: {e}")

    try:
        return db_service.get_full_fraud_graph_from_db(
            user_limit=limit,
            merch_limit=limit,
            min_fraud_rate=min_fraud_rate,
            min_tx_count=min_tx_count,
            hour_min=hour_min,
            hour_max=hour_max,
        )
    except Exception as e:
        print(f"[fraud-graph] transactions fallback failed: {e}")
        return {"nodes": [], "edges": []}


@router.get("/node-detail/{node_id:path}")
def get_node_detail(request: Request, node_id: str, limit: int = 20):
    """Detail panel data for a clicked graph node.

    `node_id` follows the convention used by `get_full_fraud_graph`:
      - `u_<user_id>` → user node → recent transactions for that user
      - `m_<merchant>` → merchant node → recent transactions for that merchant

    Backed by Postgres (log_current + transactions) so it works even when
    Memgraph is empty / freshly-restored.
    """
    _require_auth(request)
    if not node_id or len(node_id) > 80:
        raise HTTPException(status_code=400, detail="invalid node_id")
    return memgraph_service.get_node_detail(node_id, limit=limit)


@router.get("/user-summary")
def get_top_users_summary(request: Request, limit: int = 10, user_id: int | None = None):
    """Top N users with fraud rate + top merchant connections.

    Tries Memgraph first; falls back to Postgres `transactions` when Memgraph
    is empty / freshly-restored so the dashboard never shows "Tidak ada data".
    """
    _require_auth(request)
    limit = max(1, min(100, int(limit)))

    if user_id is not None:
        neighbors = memgraph_service.get_user_neighbors(user_id, limit=10)
        top_users_data = memgraph_service.get_top_users(limit=100)
        if not top_users_data:
            # Fallback path
            try:
                neighbors = db_service.get_user_neighbors_from_db_summary(user_id, limit=10)
                user_row = db_service.get_top_users_from_db(limit=100)
                user_data = next((u for u in user_row if u["user_id"] == user_id), None)
            except Exception as e:
                print(f"[user-summary] Postgres fallback failed for user_id={user_id}: {e}")
                neighbors, user_data = [], None
        else:
            user_data = next((u for u in top_users_data if u["user_id"] == user_id), None)
        fraud_rate = user_data["fraud_rate"] if user_data else 0.0
        tx_count = user_data["tx_count"] if user_data else 0
        top_merchants = [
            {
                "name": str(n["merchant_name"]),
                "count": int(n["count"]),
                "fraud_rate": float(n["fraud_rate"]),
            }
            for n in neighbors
        ]
        return [
            {
                "user_id": user_id,
                "fraud_rate": float(fraud_rate),
                "tx_count": int(tx_count),
                "top_merchants": top_merchants,
            }
        ]

    # Batch: get top users + semua neighbors sekaligus
    try:
        top_users_data = memgraph_service.get_top_users_cached(limit=limit)
    except Exception as e:
        print(f"[user-summary] get_top_users_cached failed: {e}")
        top_users_data = []
    if not top_users_data:
        # Fallback to Postgres
        try:
            top_users_data = db_service.get_top_users_from_db(limit=limit)
        except Exception as e:
            print(f"[user-summary] Postgres fallback failed: {e}")
            return []

    # Batch fetch neighbors untuk semua user_ids
    user_ids = [u["user_id"] for u in top_users_data]
    all_neighbors = {}

    if user_ids:
        # Try Memgraph batch first; fall back to per-user DB lookup on empty.
        try:
            neighbors_result = memgraph_service.get_user_neighbors_batch(user_ids, limit=5)
        except Exception as e:
            print(f"[user-summary] get_user_neighbors_batch failed: {e}")
            neighbors_result = []
        if not neighbors_result:
            for uid in user_ids:
                try:
                    nn = db_service.get_user_neighbors_from_db_summary(uid, limit=5)
                    for n in nn:
                        n["user_id"] = uid
                    all_neighbors[uid] = nn
                except Exception:
                    all_neighbors[uid] = []
        else:
            for n in neighbors_result:
                uid = n["user_id"]
                if uid not in all_neighbors:
                    all_neighbors[uid] = []
                all_neighbors[uid].append(n)

    result = []
    for u in top_users_data:
        uid = u["user_id"]
        neighbors = all_neighbors.get(uid, [])
        top_merchants = [
            {
                "name": str(n["merchant_name"]),
                "count": int(n["count"]),
                "fraud_rate": float(n["fraud_rate"]),
            }
            for n in neighbors
        ]
        result.append(
            {
                "user_id": uid,
                "fraud_rate": float(u["fraud_rate"]),
                "tx_count": int(u["tx_count"]),
                "top_merchants": top_merchants,
            }
        )
    return result


@router.get("/merchant-summary")
def get_top_merchants_summary(request: Request, limit: int = 10, name: str | None = None):
    """Top N merchants with fraud rate + top user sources.

    Tries Memgraph first; falls back to Postgres `transactions` when Memgraph
    is empty / freshly-restored.
    """
    _require_auth(request)
    limit = max(1, min(100, int(limit)))

    if name is not None:
        neighbors = memgraph_service.get_merchant_neighbors(name, limit=10)
        top_merchants_data = memgraph_service.get_top_merchants(limit=100)
        if not top_merchants_data:
            try:
                neighbors = db_service.get_merchant_neighbors_from_db_summary(name, limit=10)
                merch_row = db_service.get_top_merchants_from_db(limit=100)
                merch_data = next((m for m in merch_row if m["merchant_name"] == name), None)
            except Exception as e:
                print(f"[merchant-summary] Postgres fallback failed for name={name}: {e}")
                neighbors, merch_data = [], None
        else:
            merch_data = next((m for m in top_merchants_data if m["merchant_name"] == name), None)
        fraud_rate = merch_data["fraud_rate"] if merch_data else 0.0
        tx_count = merch_data["tx_count"] if merch_data else 0
        top_users = [
            {
                "user_id": int(n["user_id"]),
                "count": int(n["count"]),
                "fraud_rate": float(n["fraud_rate"]),
            }
            for n in neighbors
        ]
        return [
            {
                "merchant_name": str(name),
                "fraud_rate": float(fraud_rate),
                "tx_count": int(tx_count),
                "top_users": top_users,
            }
        ]

    # Batch: get top merchants + 所有 neighbors sekaligus
    try:
        top_merchants_data = memgraph_service.get_top_merchants_cached(limit=limit)
    except Exception as e:
        print(f"[merchant-summary] get_top_merchants_cached failed: {e}")
        top_merchants_data = []
    if not top_merchants_data:
        try:
            top_merchants_data = db_service.get_top_merchants_from_db(limit=limit)
        except Exception as e:
            print(f"[merchant-summary] Postgres fallback failed: {e}")
            return []

    # Batch fetch neighbors untuk semua merchant_names
    merch_names = [m["merchant_name"] for m in top_merchants_data]
    all_neighbors = {}

    if merch_names:
        try:
            neighbors_result = memgraph_service.get_merchant_neighbors_batch(merch_names, limit=5)
        except Exception as e:
            print(f"[merchant-summary] get_merchant_neighbors_batch failed: {e}")
            neighbors_result = []
        if not neighbors_result:
            for mn in merch_names:
                try:
                    nn = db_service.get_merchant_neighbors_from_db_summary(mn, limit=5)
                    for n in nn:
                        n["merchant_name"] = mn
                    all_neighbors[mn] = nn
                except Exception:
                    all_neighbors[mn] = []
        else:
            for n in neighbors_result:
                mn = n["merchant_name"]
                if mn not in all_neighbors:
                    all_neighbors[mn] = []
                all_neighbors[mn].append(n)

    result = []
    for m in top_merchants_data:
        mn = m["merchant_name"]
        neighbors = all_neighbors.get(mn, [])
        top_users = [
            {
                "user_id": int(n["user_id"]),
                "count": int(n["count"]),
                "fraud_rate": float(n["fraud_rate"]),
            }
            for n in neighbors
        ]
        result.append(
            {
                "merchant_name": mn,
                "fraud_rate": float(m["fraud_rate"]),
                "tx_count": int(m["tx_count"]),
                "top_users": top_users,
            }
        )
    return result


@router.get("/graph/filter")
def get_graph_filter(
    request: Request, type: str = "full", user_id: int | None = None, name: str | None = None
):
    """Unified graph filter by type: user, merchant, or full.

    `type=user` goes straight to Postgres (single-CTE path in
    `db_service.get_user_graph_from_db`). Skipping the Memgraph-first /
    Postgres-fallback handshake is a deliberate latency fix: a cold Memgraph
    container used to serialize a timeout before this endpoint returned, even
    though the Postgres single-CTE path is already < 300ms. The legacy
    fallback branch is kept (and tested) for when Memgraph becomes a hard
    source-of-truth again.

    `type=merchant` keeps the Memgraph-first behaviour (it is fast when warm
    and we use it for graph traversal features Memgraph does well).

    `type=full` still uses Memgraph by default — the main overview graph has
    `/fraud-graph` for explicit Postgres sourcing.
    """
    _require_auth(request)

    if type == "user" and user_id is not None:
        # Postgres-first: the user-neighborhood graph is a one-shot aggregate
        # Postgres handles cheaply via a single CTE. Memgraph's value-add
        # here is marginal (lookups), but its cold-start cost is a real hit.
        try:
            return db_service.get_user_graph_from_db(user_id)
        except Exception as e:
            print(f"[graph/filter] Postgres user graph for {user_id} failed: {e}")
            # Last-ditch Memgraph attempt — useful if Postgres is down entirely.
            try:
                graph = memgraph_service.get_graph_for_user(user_id)
                if graph.get("nodes"):
                    return graph
            except Exception as e2:
                print(f"[graph/filter] Memgraph fallback also failed: {e2}")
            return {"nodes": [], "edges": []}
    if type == "merchant" and name is not None:
        return memgraph_service.get_graph_for_merchant(name)
    if type == "full":
        return memgraph_service.get_full_fraud_graph(user_limit=10, merch_limit=10)
    return {"nodes": [], "edges": []}


@router.get("/merchant/fraud-sources")
def get_merchant_fraud_sources(request: Request, merchant: str | None = None):
    """Return fraud-only graph: merchant + users marked as FRAUD who transacted with it.
    Used in transaction detail to show where a merchant's money comes from.
    """
    _require_auth(request)
    if merchant is None:
        return {"nodes": [], "edges": []}
    return memgraph_service.get_merchant_fraud_sources(merchant_name=merchant)


@router.get("/search/users")
def search_users(request: Request, q: str = "", limit: int = 10):
    """Search users by query string using Memgraph."""
    _require_auth(request)
    if len(q) >= 1:
        return memgraph_service.search_users(query=q, limit=limit)
    return []


@router.get("/search/merchants")
def search_merchants(request: Request, q: str = "", limit: int = 10):
    """Search merchants by query string using Memgraph."""
    _require_auth(request)
    if len(q) >= 1:
        return memgraph_service.search_merchants(query=q, limit=limit)
    return []


@router.get("/users-list")
def get_users_list(request: Request, limit: int = 100):
    """Return list of all users in users table for dropdown."""
    _require_auth(request)
    with db_service.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id, fraud_rate
                FROM users
                ORDER BY fraud_rate DESC
                LIMIT %s
            """,
                (limit,),
            )
            return [{"user_id": int(r[0]), "fraud_rate": float(r[1])} for r in cur.fetchall()]


@router.get("/merchants-list")
def get_merchants_list(request: Request, limit: int = 100):
    """Return list of all merchants in merchants table for dropdown."""
    _require_auth(request)
    with db_service.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT merchant_name, fraud_rate
                FROM merchants
                ORDER BY fraud_rate DESC
                LIMIT %s
            """,
                (limit,),
            )
            return [
                {"merchant_name": str(r[0]), "fraud_rate": float(r[1] or 0)} for r in cur.fetchall()
            ]


@router.post("/sync-fraud-edges")
def sync_fraud_edges(request: Request):
    """Bulk sync all FRAUD edges from PostgreSQL to Memgraph.
    Scans transactions table for is_fraud=1 and marks each edge in Memgraph.
    """
    _require_auth(request)
    with db_service.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT user_id, merchant_name
                FROM transactions
                WHERE is_fraud = 1
            """)
            pairs = [{"user_id": int(r[0]), "merchant_name": str(r[1])} for r in cur.fetchall()]
    marked = memgraph_service.sync_all_fraud_edges_from_db(pairs)
    return {"success": True, "marked": marked}
