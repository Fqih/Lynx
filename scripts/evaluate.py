"""Measure the bundled GAT on YOUR labelled history.

    python -m scripts.evaluate --limit 2000

Reads labelled rows from Lynx's `transactions` table (import yours first with
scripts/sync_source.py), scores each through the same preprocessing and
subgraph path as live inference, and prints ROC-AUC, PR-AUC, and precision /
recall / F1 at the configured threshold. It does not modify any tables, but
each scored row is appended to the in-memory live graph.
"""

import argparse
import json

import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from core.inference.predict import preprocess_transaction
from core.explainer import get_subgraph
from core.model.model import get_graph_state, load_graph, load_model
from services import db_service

_SQL = """
    SELECT user_id, merchant_name, amount, hour, mcc, zip, is_online, use_chip, has_error, is_fraud
    FROM transactions
    WHERE amount IS NOT NULL
    ORDER BY "timestamp" NULLS LAST, tx_id
    LIMIT %s
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--threshold", type=float, help="override config/thresholds.json")
    args = ap.parse_args()

    with open("config/thresholds.json") as fh:
        threshold = args.threshold if args.threshold is not None else float(json.load(fh)["GAT"])

    load_graph()
    model = load_model()
    get_graph_state()

    with db_service.get_conn() as conn, conn.cursor() as cur:
        cur.execute(_SQL, (args.limit,))
        rows = cur.fetchall()
    if not rows:
        raise SystemExit("no labelled rows in `transactions`; run scripts/sync_source.py first")

    y_true, y_score = [], []
    for uid, merchant, amount, hour, mcc, zip_, online, chip, err, fraud in rows:
        tx = {
            "user_id": uid,
            "merchant_name": merchant,
            "amount": float(amount),
            "hour": int(hour or 0),
            "mcc": float(mcc or 0),
            "zip": float(zip_ or 0),
            "is_online": bool(online),
            "use_chip": bool(chip),
            "has_error": bool(err),
        }
        x, edge_index, node_idx, _ = preprocess_transaction(tx)
        sub_x, sub_ei, sub_idx, _ = get_subgraph(
            node_idx, edge_index, x, num_hops=1, max_neighbors=50
        )
        with torch.inference_mode():
            out = model(sub_x, sub_ei)
        y_score.append(float(torch.exp(out)[sub_idx, 1]))
        y_true.append(int(fraud))

    pos = sum(y_true)
    print(f"rows={len(y_true)} fraud={pos} ({pos / len(y_true):.2%}) threshold={threshold:.4f}")
    if pos in (0, len(y_true)):
        raise SystemExit("need both fraud and non-fraud rows to compute AUC")
    pred = [int(s > threshold) for s in y_score]
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    print(f"ROC-AUC   {roc_auc_score(y_true, y_score):.4f}")
    print(f"PR-AUC    {average_precision_score(y_true, y_score):.4f}")
    print(f"precision {p:.4f}  recall {r:.4f}  F1 {f1:.4f}")


if __name__ == "__main__":
    main()
