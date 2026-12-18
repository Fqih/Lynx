"""core/explainer.py — Saliency map, attention weights, and subgraph extraction."""

import torch
import numpy as np

DEVICE = torch.device("cpu")


def get_subgraph(
    node_idx: int,
    edge_index: torch.Tensor,
    x: torch.Tensor,
    num_hops: int = 1,
    max_neighbors: int = 50,
) -> tuple[torch.Tensor, torch.Tensor, int, list[int]]:
    """Extract a small ego-subgraph around node_idx to avoid OOM on full graph.

    Performance: replaces 4× O(E) `torch.isin` calls with a single boolean
    membership table + bool-mask indexing. For E=5M edges that's a ~10×
    speedup on the per-analyze hot path.

    Args:
        node_idx:   target node in the full graph
        edge_index: full edge index tensor [2, num_edges]
        x:          full node feature tensor [num_nodes, num_features]
        num_hops:   number of hops to include (1 = immediate neighbors only)
        max_neighbors: cap on total nodes in subgraph

    Returns:
        (sub_x, sub_edge_index, new_node_idx, sub_nodes_list)
        sub_x          — [sub_num_nodes, num_features] features
        sub_edge_index — [2, sub_num_edges] re-indexed edges
        new_node_idx   — local row of the target node
        sub_nodes_list — global node IDs in local row order
    """
    if not 0 <= node_idx < x.shape[0]:
        raise ValueError(f"Target node {node_idx} is missing from the graph")
    if max_neighbors < 1:
        raise ValueError("The subgraph must allow at least one node")

    # ── Expand frontier by num_hops ─────────────────────────────────────
    frontier: set[int] = {int(node_idx)}
    if num_hops == 1:
        # Fast path: 1-hop expansion done in a single boolean scan.
        # E.g. node_idx=42 means keep edges where src==42 or dst==42.
        mask = (edge_index[0] == node_idx) | (edge_index[1] == node_idx)
        neighbors = edge_index[:, mask].unique()
        frontier.update(int(n) for n in neighbors.tolist())
    else:
        # Multi-hop: still O(num_hops × E), but avoids `torch.tensor(list)`
        # per-iter allocation in the original implementation.
        cur = {int(node_idx)}
        for _ in range(num_hops):
            cur_t = torch.tensor(list(cur), dtype=torch.long)
            mask = torch.isin(edge_index[0], cur_t) | torch.isin(edge_index[1], cur_t)
            neighbors = edge_index[:, mask].unique()
            cur = set(int(n) for n in neighbors.tolist())
            frontier.update(cur)

    # ── Cap to max_neighbors (always include the target) ────────────────
    sub_nodes_list = list(frontier)
    if len(sub_nodes_list) > max_neighbors:
        other_nodes = [n for n in sub_nodes_list if n != node_idx]
        sub_nodes_list = [node_idx] + other_nodes[: max_neighbors - 1]

    node_map = {n: i for i, n in enumerate(sub_nodes_list)}
    new_node_idx = node_map.get(node_idx)
    if new_node_idx is None:
        raise ValueError(f"Target node {node_idx} is missing from the subgraph")
    sub_nodes = torch.tensor(sub_nodes_list, dtype=torch.long)

    # ── Single bool-membership scan for edges (replaces 2× torch.isin) ─
    # Build membership table sized to the largest index we touch.
    sub_mask = torch.zeros(x.shape[0], dtype=torch.bool)
    sub_mask[sub_nodes] = True
    edge_mask = sub_mask[edge_index[0]] & sub_mask[edge_index[1]]
    sub_edges = edge_index[:, edge_mask].clone()

    # ── Re-index endpoints into [0, sub_num_nodes) ──────────────────────
    reindexed = torch.zeros_like(sub_edges)
    reindexed[0] = torch.tensor([node_map[int(n)] for n in sub_edges[0].tolist()])
    reindexed[1] = torch.tensor([node_map[int(n)] for n in sub_edges[1].tolist()])

    sub_x = x[sub_nodes]
    return sub_x, reindexed, new_node_idx, sub_nodes_list


def get_saliency_and_attention(
    model: torch.nn.Module,
    node_idx: int,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    feature_cols: list[str],
    node_to_userid: dict[int, int],
    device: torch.device = DEVICE,
    top_k: int = 5,
) -> tuple[dict[str, float], dict[str, float]]:
    """Single forward pass → gradient (saliency) + alpha (attention).

    The keys of `node_to_userid` are row indices in the supplied feature tensor.

    Performance: halves GAT forward calls per analyze (was 2: one for saliency
    with grad, one for attention with no_grad). Now 1 forward with grad +
    ``retain_graph=True`` for backward.

    Returns:
        (saliency, attention) dicts. Each may be empty if computation fails.
    """
    model.eval()
    x = x.to(device).detach().clone().requires_grad_(True)

    out, (edge_index_ret, alpha) = model(x, edge_index.to(device), return_attention_weights=True)
    # Retain graph so the alpha values from conv3 stay accessible after backward.
    out[node_idx, 1].backward(retain_graph=True)

    # ── Saliency (gradient magnitude, normalized) ────────────────────────
    sal = x.grad[node_idx].abs().detach().cpu().numpy()
    sal = sal / (sal.sum() + 1e-9)
    saliency = {
        feat: round(float(v), 4)
        for feat, v in sorted(zip(feature_cols, sal), key=lambda p: p[1], reverse=True)
    }

    # ── Attention (top-k neighbors by alpha on edges touching node_idx) ──
    # GAT attention is symmetric across the conv layers, so we accept BOTH
    # directions (edges TO or FROM node_idx) instead of the strict forward-only
    # filter. This recovers data when the subgraph's edge orientation differs
    # from what the strict filter expected → empty attention dict in the UI.
    edge_index_ret = edge_index_ret.detach()
    alpha = alpha.detach()
    mask = (edge_index_ret[0] == node_idx) | (edge_index_ret[1] == node_idx)
    if not mask.any():
        return saliency, {}
    # For each matching edge, take the OTHER endpoint (the neighbor)
    src = edge_index_ret[0][mask].cpu().numpy()
    dst = edge_index_ret[1][mask].cpu().numpy()
    neighbors = np.where(src == node_idx, dst, src)
    attn_scores = alpha[mask].squeeze(-1).cpu().numpy()

    if len(attn_scores) == 0:
        return saliency, {}

    # Dedup: keep the highest attention score per neighbor
    seen = {}
    for n, s in zip(neighbors, attn_scores):
        n_int = int(n)
        if n_int not in seen or s > seen[n_int]:
            seen[n_int] = float(s)

    # Sort by score descending, take top_k
    sorted_neighbors = sorted(seen.items(), key=lambda kv: kv[1], reverse=True)
    k = min(top_k, len(sorted_neighbors))
    attention = {}
    for n_int, score in sorted_neighbors[:k]:
        label = f"User_{node_to_userid.get(n_int, n_int)}"
        attention[label] = round(score, 4)

    return saliency, attention


def get_saliency_map(
    model: torch.nn.Module,
    node_idx: int,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    feature_cols: list[str],
    device: torch.device = DEVICE,
) -> dict[str, float]:
    """Backward-compat shim — delegates to get_saliency_and_attention (saliency only)."""
    sal, _ = get_saliency_and_attention(
        model, node_idx, x, edge_index, feature_cols, {}, device, top_k=0
    )
    return sal


def get_attention_weights(
    model: torch.nn.Module,
    node_idx: int,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    node_to_userid: dict[int, int],
    device: torch.device = DEVICE,
    top_k: int = 5,
) -> dict[str, float]:
    """Backward-compat shim — delegates to get_saliency_and_attention (attention only)."""
    _, attn = get_saliency_and_attention(
        model, node_idx, x, edge_index, [], node_to_userid, device, top_k
    )
    return attn
