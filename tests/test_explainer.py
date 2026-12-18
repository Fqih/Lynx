"""tests/test_explainer.py — Tests for core/explainer.py.

Covers the most important XAI primitives in the skripsi: saliency map
(gradient-based feature importance) and attention weights (GAT neighbor
influence). Without these, the headline "Penjelasan Agentic" feature could
silently break (e.g. x.grad None → all zeros) without any test catching it.
"""

import torch
import pytest

from core.explainer import (
    get_subgraph,
    get_saliency_and_attention,
    get_saliency_map,
    get_attention_weights,
)
from core.model.model import GAT


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def tiny_graph() -> tuple[torch.Tensor, torch.Tensor]:
    """6-node ring graph with 3 features per node."""
    # Ring: 0-1-2-3-4-5-0
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0],
            [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 0, 5],
        ],
        dtype=torch.long,
    )
    torch.manual_seed(42)
    x = torch.randn(6, 4)
    return x, edge_index


@pytest.fixture
def tiny_model() -> GAT:
    """Small GAT: in=4, hidden=8/8, hidden3=4, heads=2/2/1."""
    torch.manual_seed(42)
    return GAT(
        in_channels=4,
        hidden1=8,
        hidden2=8,
        hidden3=4,
        heads1=2,
        heads2=2,
        dropout=0.0,
        attn_drop=0.0,
    )


# ── get_subgraph ────────────────────────────────────────────────────────────


def test_subgraph_target_index_matches_feature_row(tiny_graph):
    """The returned index points to the target's original feature row."""
    x, edge_index = tiny_graph
    for target in (0, 1, 3, 5):
        sub_x, _, new_idx, global_nodes = get_subgraph(target, edge_index, x)
        assert global_nodes[new_idx] == target
        torch.testing.assert_close(sub_x[new_idx], x[target])


def test_subgraph_respects_max_neighbors(tiny_graph):
    """The truncated subgraph keeps the target and no duplicate node IDs."""
    x, edge_index = tiny_graph
    sub_x, _, local_idx, global_nodes = get_subgraph(0, edge_index, x, num_hops=10, max_neighbors=3)
    assert sub_x.shape[0] == len(set(global_nodes)) == 3
    assert global_nodes[local_idx] == 0
    torch.testing.assert_close(sub_x[local_idx], x[0])


def test_subgraph_edges_rewired_into_local_index_space(tiny_graph):
    """Re-indexed edges should reference only subgraph node ids (0..N-1)."""
    x, edge_index = tiny_graph
    sub_x, sub_e, _, _ = get_subgraph(2, edge_index, x, num_hops=1, max_neighbors=10)
    n = sub_x.shape[0]
    assert sub_e.max().item() < n, "edge endpoints must be < n_sub_nodes"
    assert sub_e.min().item() >= 0


def test_subgraph_target_present_in_subgraph(tiny_graph):
    """1-hop expansion: target's direct neighbors should be included."""
    x, edge_index = tiny_graph
    # Node 1 has direct edges to {0, 2, 5} in the ring.
    sub_x, _, _, _ = get_subgraph(1, edge_index, x, num_hops=1, max_neighbors=50)
    # Subgraph must contain the target + neighbors — at least 3 nodes.
    assert sub_x.shape[0] >= 3


# ── get_saliency_and_attention ──────────────────────────────────────────────


def test_saliency_returns_all_features(tiny_model, tiny_graph):
    """Saliency dict must have one entry per feature_cols entry."""
    x, edge_index = tiny_graph
    feature_cols = ["f1", "f2", "f3", "f4"]
    sal, attn = get_saliency_and_attention(
        tiny_model,
        node_idx=1,
        x=x,
        edge_index=edge_index,
        feature_cols=feature_cols,
        node_to_userid={},
        top_k=3,
    )
    assert set(sal.keys()) == set(feature_cols), f"missing features in saliency: {set(sal.keys())}"
    # All values are floats in [0, 1]
    for v in sal.values():
        assert isinstance(v, float)
        assert 0.0 <= v <= 1.0


def test_saliency_sums_to_one(tiny_model, tiny_graph):
    """Saliency is a normalized distribution over features."""
    x, edge_index = tiny_graph
    feature_cols = ["f1", "f2", "f3", "f4"]
    sal, _ = get_saliency_and_attention(
        tiny_model,
        node_idx=1,
        x=x,
        edge_index=edge_index,
        feature_cols=feature_cols,
        node_to_userid={},
        top_k=3,
    )
    total = sum(sal.values())
    assert abs(total - 1.0) < 1e-3, f"saliency should sum to ~1, got {total}"


def test_saliency_is_sorted_descending(tiny_model, tiny_graph):
    """Saliency returned by `sorted(..., reverse=True)` — first entry is highest."""
    x, edge_index = tiny_graph
    sal, _ = get_saliency_and_attention(
        tiny_model,
        node_idx=1,
        x=x,
        edge_index=edge_index,
        feature_cols=["f1", "f2", "f3", "f4"],
        node_to_userid={},
    )
    vals = list(sal.values())
    for i in range(len(vals) - 1):
        assert vals[i] >= vals[i + 1], "saliency must be sorted descending"


def test_attention_returns_top_k_neighbors(tiny_model, tiny_graph):
    """Attention dict should have at most top_k entries."""
    x, edge_index = tiny_graph
    sal, attn = get_saliency_and_attention(
        tiny_model,
        node_idx=1,
        x=x,
        edge_index=edge_index,
        feature_cols=["f1", "f2", "f3", "f4"],
        node_to_userid={0: 100, 2: 102, 5: 105},
        top_k=3,
    )
    assert len(attn) <= 3
    # Each entry's label starts with "User_"
    for label in attn:
        assert label.startswith("User_"), f"bad label: {label}"


def test_attention_handles_unknown_neighbor(tiny_model, tiny_graph):
    """Neighbors not in node_to_userid should still get a label (fallback to raw id)."""
    x, edge_index = tiny_graph
    _, attn = get_saliency_and_attention(
        tiny_model,
        node_idx=1,
        x=x,
        edge_index=edge_index,
        feature_cols=["f1"],
        node_to_userid={},
        top_k=5,
    )
    for label in attn:
        # Even with empty map, the fallback must produce a valid label
        assert "User_" in label


def test_attention_scores_are_in_unit_range(tiny_model, tiny_graph):
    """Attention alpha is from softmax → all scores in (0, 1]."""
    x, edge_index = tiny_graph
    _, attn = get_saliency_and_attention(
        tiny_model,
        node_idx=1,
        x=x,
        edge_index=edge_index,
        feature_cols=["f1"],
        node_to_userid={i: i for i in range(6)},
    )
    for score in attn.values():
        assert 0.0 < score <= 1.0


def test_attention_dedups_neighbors(tiny_model, tiny_graph):
    """If a neighbor appears on multiple edges (forward + reverse), only the
    highest-scoring one is kept. This is the new ROBUST behavior — the old
    strict-forward-only filter returned empty when subgraph edges were reversed."""
    x, edge_index = tiny_graph
    # Node 1 has edges to {0, 2, 5} (forward) — but GAT also produces reverse edges
    # after subgraph re-indexing. Relaxed filter should now return all 3 neighbors.
    _, attn = get_saliency_and_attention(
        tiny_model,
        node_idx=1,
        x=x,
        edge_index=edge_index,
        feature_cols=["f1"],
        node_to_userid={i: 100 + i for i in range(6)},
        top_k=5,
    )
    # Each neighbor should appear at most once
    labels = list(attn.keys())
    assert len(labels) == len(set(labels)), f"duplicate neighbors: {labels}"
    # And there should be at least 1 neighbor (proves the filter is no longer empty)
    assert len(attn) >= 1, "attention dict should not be empty for a connected target"


# ── Backward-compat shims ───────────────────────────────────────────────────


def test_saliency_map_shim_returns_dict(tiny_model, tiny_graph):
    """get_saliency_map (legacy) must still return a feature→importance dict."""
    x, edge_index = tiny_graph
    sal = get_saliency_map(tiny_model, 1, x, edge_index, ["f1", "f2", "f3", "f4"])
    assert isinstance(sal, dict)
    assert len(sal) == 4


def test_attention_weights_shim_returns_dict(tiny_model, tiny_graph):
    """get_attention_weights (legacy) must still return a neighbor→score dict."""
    x, edge_index = tiny_graph
    attn = get_attention_weights(tiny_model, 1, x, edge_index, {0: 100}, top_k=2)
    assert isinstance(attn, dict)
    assert len(attn) <= 2
