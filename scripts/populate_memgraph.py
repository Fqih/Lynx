"""scripts/populate_memgraph.py — Bulk-populate Memgraph from Postgres.

Source data: `log_current` (the demo/transactions log), NOT the legacy IBM
`transactions` table (which is 24M unrelated historical rows that would
overwhelm Memgraph and have no link back to our prediction_label).

The fraud signal we use is `prediction_label = 'FRAUD'` (set during analysis)
when available, with a fallback to `review_status = 'rejected'` for rows that
were only ever reviewed without analysis.

⚠️  This script **wipes** Memgraph before repopulating. Run it ONLY against
an empty / freshly-restored container. To re-populate against an existing
graph, edit the script or use a more granular operator.

Run from inside the lynx-api container:

    docker exec lynx-api python /tmp/populate_memgraph.py

What it does:
1. Wipes Memgraph (DROP all nodes + edges).
2. Reads each analyzed/predicted row from `log_current`.
3. Creates User + Merchant nodes with computed fraud_rate and tx_count.
4. Creates TRANSACTION edges with hour, log_id.

First-deploy / Memgraph-restored hook. `mark_transaction_fraud()` in
memgraph_service only sets `t.is_fraud` on edges that already exist — it is
a no-op against an empty graph.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

from neo4j import GraphDatabase

from services import db_service


MG_URI = os.getenv("MEMGRAPH_URI", "bolt://host.docker.internal:7687")
MG_USER = os.environ["MEMGRAPH_USER"]
MG_PASS = os.environ["MEMGRAPH_PASSWORD"]


_SQL = """
    SELECT
        log_id,
        user_id,
        merchant_name,
        hour,
        prediction_label,
        review_status
    FROM log_current
"""


def _is_fraud(prediction_label: Optional[str], review_status: Optional[str]) -> bool:
    """Demo-app fraud signal: model flag OR finance rejection."""
    return prediction_label == "FRAUD" or review_status == "rejected"


def main() -> int:
    # 1. Read transactions from log_current
    with db_service.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(_SQL)
            rows = cur.fetchall()

    if not rows:
        print("[populate] no rows in log_current — nothing to do")
        return 0

    print(f"[populate] {len(rows)} rows found in log_current")

    # 2. Aggregate per (user, merchant) into node-level stats
    user_total: dict[int, int] = {}
    user_fraud: dict[int, int] = {}
    merch_total: dict[str, int] = {}
    merch_fraud: dict[str, int] = {}

    for _log_id, user_id, merchant_name, _hour, prediction_label, review_status in rows:
        u = int(user_id)
        m = str(merchant_name)
        is_fraud = _is_fraud(prediction_label, review_status)

        user_total[u] = user_total.get(u, 0) + 1
        merch_total[m] = merch_total.get(m, 0) + 1
        if is_fraud:
            user_fraud[u] = user_fraud.get(u, 0) + 1
            merch_fraud[m] = merch_fraud.get(m, 0) + 1

    print(f"[populate] {len(user_total)} unique users, {len(merch_total)} unique merchants")

    # 3. Connect to Memgraph and wipe
    driver = GraphDatabase.driver(MG_URI, auth=(MG_USER, MG_PASS))
    with driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
        print("[populate] Memgraph wiped")

        # 4. Bulk-create User nodes
        user_rows = [
            {
                "uid": uid,
                "fr": user_fraud.get(uid, 0) / max(user_total[uid], 1),
                "tx": user_total[uid],
            }
            for uid in user_total
        ]
        s.run(
            """
            UNWIND $rows AS r
            MERGE (u:User {userId: r.uid})
            SET u.fraud_rate         = r.fr,
                u.total_transactions = r.tx
            """,
            rows=user_rows,
        )
        print(f"[populate] {len(user_rows)} User nodes created")

        # 5. Bulk-create Merchant nodes
        merch_rows = [
            {"mname": m, "fr": merch_fraud.get(m, 0) / max(merch_total[m], 1), "tx": merch_total[m]}
            for m in merch_total
        ]
        s.run(
            """
            UNWIND $rows AS r
            MERGE (m:Merchant {name: r.mname})
            SET m.fraud_rate         = r.fr,
                m.total_transactions = r.tx
            """,
            rows=merch_rows,
        )
        print(f"[populate] {len(merch_rows)} Merchant nodes created")

        # 6. Bulk-create TRANSACTION edges with log_id as a unique key
        edge_rows = [
            {
                "uid": int(u),
                "mname": str(m),
                "hour": int(h),
                "log_id": int(lid),
                "is_fraud": bool(_is_fraud(pl, rs)),
            }
            for (lid, u, m, h, pl, rs) in rows
        ]
        s.run(
            """
            UNWIND $rows AS r
            MATCH (u:User {userId: r.uid}), (m:Merchant {name: r.mname})
            MERGE (u)-[t:TRANSACTION {log_id: r.log_id}]->(m)
            SET t.hour     = r.hour,
                t.is_fraud = r.is_fraud
            """,
            rows=edge_rows,
        )
        print(f"[populate] {len(edge_rows)} TRANSACTION edges created")

    driver.close()

    print("[populate] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ── VPS persistence note ─────────────────────────────────────────────────────
#
# On the VPS, `lynx-memgraph` runs as an ad-hoc `docker run`. To prevent
# losing the graph on container recreation, ALWAYS start it with a host-
# backed volume on /var/lib/memgraph:
#
#   docker run -d --name lynx-memgraph --restart unless-stopped \
#       -p 7687:7687 -p 7444:7444 \
#       -e MEMGRAPH_USER=<user> -e MEMGRAPH_PASSWORD=<password> \
#       -v lynx-mgdata:/var/lib/memgraph \
#       -v /path/to/mg_log:/var/log/memgraph \
#       memgraph/memgraph-platform:latest
#
#   docker network connect --alias memgraph lynx_default lynx-memgraph
#
# `~/mg_log` only collects Memgraph's stdout/stderr — the actual graph data
# lives in `/var/lib/memgraph` inside the container, so that path must be
# backed by a named or host-bound volume for state to survive restarts.
# Without this, every recreate wipes the graph.
#
# `MEMGRAPH_URI` in .env on the VPS should be `bolt://memgraph:7687` (Docker
# DNS) and the container must be attached to the `lynx_default` compose
# network so the API can resolve it by name.
