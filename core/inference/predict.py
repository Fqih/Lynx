"""core/inference/predict.py — Feature engineering, graph update, and GAT prediction."""

import math
import json
import os
import datetime
import threading
import torch
from pathlib import Path
import pandas as pd
from functools import lru_cache

from core.model.model import get_graph_state
from services import db_service

BASE_DIR = Path(__file__).parent.parent.parent.resolve()
DEVICE = torch.device("cpu")

# ── Thread-safety: same lock used by api/routes/transactions.py ───────────────
_graph_state_lock = threading.Lock()

# ── Live-graph sliding window ──────────────────────────────────────────────────
# Each inference appends one node + 2 edges to the in-memory graph. Without a
# cap, the graph grows unboundedly and the process eventually OOMs. We use a
# rolling window so only the most-recent N live-transaction nodes are retained.
# (The static training graph in models/edge_index.pt is preserved — we only
# evict the *append-only* live node/edge entries.)
LIVE_GRAPH_WINDOW = int(os.getenv("LIVE_GRAPH_WINDOW", "5000"))


# ── Cached resources ────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _get_threshold() -> float:
    """Load fraud threshold from thresholds.json (cached)."""
    with open(BASE_DIR / "config" / "thresholds.json", "r") as f:
        data = json.load(f)
    return float(data.get("GAT", 0.5))


@lru_cache(maxsize=1)
def _get_user_stats_df():
    """Load user_stats.csv once and cache it."""
    return pd.read_csv(BASE_DIR / "data" / "user_stats.csv", index_col="User")


def _evict_old_live_entries(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    node_to_userid: dict,
    live_start_idx: int,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Drop the oldest live entries so the total stays within `window`.

    We split the graph into:
      - static training portion (indices [0, live_start_idx))  ← always kept
      - live append portion  (indices [live_start_idx, N))    ← FIFO-evicted

    This preserves the training graph intact while bounding live memory.
    """
    total_nodes = x.shape[0]
    live_count = total_nodes - live_start_idx

    if live_count <= window:
        return x, edge_index, node_to_userid

    # Number of nodes to drop from the front of the live portion.
    drop = live_count - window
    drop_to = live_start_idx + drop  # first index that survives

    # Rebuild node features: keep [0:drop_to], drop the rest of the live tail.
    new_x = x[:drop_to].clone()

    # Rebuild edges: keep any edge where BOTH endpoints are in the surviving
    # node set, OR where exactly one endpoint is in the static (untouched)
    # portion and the other is in the surviving live tail.
    src, dst = edge_index[0], edge_index[1]
    src_kept = src < drop_to
    dst_kept = dst < drop_to
    edge_mask = src_kept | dst_kept
    new_edges = edge_index[:, edge_mask].clone()

    # Re-index surviving live nodes down by `drop` so node IDs stay contiguous.
    live_offset = torch.tensor(
        [(-drop if (live_start_idx <= i) else 0) for i in range(new_x.shape[0])],
        dtype=torch.long,
    )
    new_edges[0] = new_edges[0] + live_offset[new_edges[0]]
    new_edges[1] = new_edges[1] + live_offset[new_edges[1]]

    # Trim node_to_userid mapping.
    new_map = {idx: node_to_userid[idx] for idx in range(drop_to) if idx in node_to_userid}

    return new_x, new_edges, new_map


def preprocess_transaction(
    tx_input: dict,
) -> tuple[torch.Tensor, torch.Tensor, int, dict[int, int]]:
    """Build feature vector for a transaction, append to live graph (bounded).

    Args:
        tx_input: {
            "user_id": int,
            "merchant_name": str,
            "amount": float,          ← raw amount (NOT log-transformed)
            "hour": int,
            "mcc": float,
            "zip": float,
            "is_online": bool,
            "use_chip": bool,
            "is_swipe": bool,
            "has_error": bool,
        }

    Returns:
        (x, edge_index, node_idx, node_to_userid) — updated graph tensors,
        the index of the appended target node, and the graph's user mapping.
    """
    gs = get_graph_state()
    feature_cols = gs["feature_cols"]
    scaler = gs["scaler"]

    user_id = int(tx_input["user_id"])
    amount = float(tx_input["amount"])
    hour = int(tx_input["hour"])
    mcc = float(tx_input.get("mcc", 0))
    zip_code = float(tx_input.get("zip", 0))

    # ── Real-time PostgreSQL queries ────────────────────────────────────────

    try:
        tx_count = db_service.get_tx_count_by_user(user_id)
    except Exception:
        tx_count = 0

    try:
        merchant_fraud_rate = db_service.get_merchant_fraud_rate(tx_input.get("merchant_name", ""))
    except Exception:
        merchant_fraud_rate = 0.0

    try:
        last_ts = db_service.get_last_transaction_time(user_id)
        if last_ts:
            delta_seconds = (datetime.datetime.now() - last_ts).total_seconds()
            time_delta_log = math.log1p(max(delta_seconds, 0))
        else:
            time_delta_log = 0.0
    except Exception:
        time_delta_log = 0.0

    try:
        user_stats_df = _get_user_stats_df()
        if user_id in user_stats_df.index:
            mean_amt = float(user_stats_df.loc[user_id, "u_amt_mean"])
            std_amt = float(user_stats_df.loc[user_id, "u_amt_std"])
            if std_amt and std_amt > 0:
                amount_zscore_user = (amount - mean_amt) / std_amt
            else:
                amount_zscore_user = 0.0
        else:
            amount_zscore_user = 0.0
    except Exception:
        amount_zscore_user = 0.0

    # ── Derived features ────────────────────────────────────────────────────
    amount_log = math.log1p(amount)
    now = datetime.datetime.now()
    day_of_week = now.weekday()
    is_weekend = 1 if day_of_week >= 5 else 0
    tx_count_1h = tx_count  # proxy; could be replaced by a time-window query

    raw_features = [
        amount_log,
        amount_zscore_user,
        time_delta_log,
        hour,
        day_of_week,
        is_weekend,
        mcc,
        zip_code,
        1 if tx_input.get("is_online") else 0,
        1 if tx_input.get("use_chip") else 0,
        1 if tx_input.get("has_error") else 0,
        tx_count,
        tx_count_1h,
        merchant_fraud_rate,
    ]

    if len(raw_features) != len(feature_cols):
        raise ValueError(
            f"Feature count mismatch: got {len(raw_features)}, "
            f"expected {len(feature_cols)} ({feature_cols})"
        )

    scaled = scaler.transform([raw_features])
    x_new = torch.tensor(scaled, dtype=torch.float32).squeeze(0)

    # ── Append node to live graph (bounded by sliding window) ──────────────
    # Hold the lock for the entire read-modify-write of the singleton graph
    # state. Concurrent analyze requests would otherwise interleave the
    # cat/bound/reassign steps and leave the graph in a torn state.
    with _graph_state_lock:
        current_x = gs["x"]
        current_edge_index = gs["edge_index"]
        next_idx = gs["next_node_idx"]
        live_start_idx = gs.get("live_start_idx", current_x.shape[0])

        new_x = torch.cat([current_x, x_new.unsqueeze(0)], dim=0)

        # Self-loop + edge to the most-recent node so attention can flow.
        num_existing = current_x.shape[0]
        src = torch.tensor([next_idx, next_idx], dtype=torch.long)
        dst = torch.tensor([next_idx, max(num_existing - 1, 0)], dtype=torch.long)
        new_edge = torch.stack([src, dst], dim=0)
        new_edge_index = torch.cat([current_edge_index, new_edge], dim=1)

        # ── Bound the live portion ───────────────────────────────────────
        new_x, new_edge_index, new_node_to_userid = _evict_old_live_entries(
            new_x,
            new_edge_index,
            gs["node_to_userid"],
            live_start_idx=live_start_idx,
            window=LIVE_GRAPH_WINDOW,
        )

        # next_idx may have shifted due to eviction; recompute.
        # The newly-appended node lives at the LAST index of new_x
        # (index = shape[0] - 1), not shape[0] (which would be one past the end
        # — classic off-by-one that surfaces as "index N out of bounds for size N").
        new_next_idx = new_x.shape[0] - 1
        new_node_to_userid[new_next_idx] = user_id

        gs["x"] = new_x
        gs["edge_index"] = new_edge_index
        gs["node_to_userid"] = new_node_to_userid
        gs["next_node_idx"] = new_next_idx + 1

    return new_x, new_edge_index, new_next_idx, new_node_to_userid
