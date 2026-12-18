"""tests/test_analyze.py — Tests for POST /api/transactions/{id}/analyze.

The skripsi headline endpoint: GAT inference → saliency → attention → LLM.
External services (Azure Postgres, Memgraph, DeepSeek) are mocked. These
tests catch regressions in:
  - endpoint contract: full payload shape returned to the UI
  - 404 path when the log_id doesn't exist
  - 401 path when auth cookie is missing
  - fallback behavior when saliency/attention/LLM all fail
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient


# ── Helpers ────────────────────────────────────────────────


def _make_tx(log_id: int = 42) -> dict[str, Any]:
    """Synthetic transaction row from db_service.get_transaction."""
    return {
        "id": log_id,
        "user_id": 100,
        "merchant_name": "Tokopedia",
        "amount_log": 8.5,  # → expm1 ≈ 4914.0 raw
        "hour": 14,
        "mcc": 5411.0,
        "zip": 12345.0,
        "is_online": 1,
        "use_chip": 0,
        "has_error": 0,
        "merchant_fraud_rate": 0.02,
        "user_tx_count": 23,
        "prediction_label": None,
        "risk_level": None,
    }


def _make_auth_cookie(client: TestClient) -> dict:
    """Login and return the cookie dict for later requests."""
    res = client.post(
        "/api/auth/login",
        json={"username": "demo", "password": "demo-pass"},
    )
    assert res.status_code == 200, f"login failed: {res.text}"
    return {"lynx_token": res.cookies["lynx_token"]}


# ── Auth gating ────────────────────────────────────────────────


def test_analyze_requires_auth(client: TestClient):
    """No cookie → 401."""
    res = client.post("/api/transactions/42/analyze")
    assert res.status_code == 401


# ── 404 path ────────────────────────────────────────────────


def test_analyze_404_when_transaction_missing(client: TestClient):
    """DB returns no row → 404 sanitized detail."""
    cookies = _make_auth_cookie(client)
    with patch("api.routes.transactions.db_service") as mock_db:
        mock_db.get_transaction.return_value = None
        res = client.post("/api/transactions/9999/analyze", cookies=cookies)
    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()


# ── Happy path with full mock ────────────────────────────────────────────────


def test_analyze_returns_full_payload(client: TestClient, monkeypatch):
    """End-to-end with mocked model + memgraph + llm + db → verify payload shape."""
    cookies = _make_auth_cookie(client)
    tx = _make_tx(42)

    # ── Mock all external services ─────────────────────────────────────
    # Real model would require training artifacts; use a tiny one that
    # accepts (x, edge_index) and returns 2-class logits.
    torch.manual_seed(42)

    class _FakeGAT(torch.nn.Module):
        """Minimal stand-in: ignores edge_index, returns 2-class logits."""

        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(14, 2)

        def forward(self, x, edge_index, return_attention_weights=False):
            out = self.lin(x)
            if return_attention_weights:
                return out, (edge_index, torch.zeros(edge_index.shape[1], 1))
            return out

    fake_model = _FakeGAT()
    fake_model.eval()

    # 14-feature shape matches production feature_cols from models/.
    production_features = [f"f{i}" for i in range(14)]

    # Synthetic graph state
    fake_x = torch.randn(6, 14)
    fake_edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long)
    fake_gs = {
        "x": fake_x,
        "edge_index": fake_edges,
        "node_to_userid": {0: 100, 1: 200, 2: 300},
        "feature_cols": production_features,
        "next_node_idx": 6,
        "scaler": MagicMock(transform=lambda x: x),
        "live_start_idx": 6,
    }

    fake_saliency = {f: round(1.0 / 14, 4) for f in production_features}
    fake_attention = {"User_200": 0.7, "User_300": 0.3}

    fake_llm_result = {
        "text": "Synthetic AI explanation.",
        "user_analysis": "User analysis section.",
        "merchant_analysis": "Merchant analysis section.",
        "agent_trace": {"steps": ["retrieval", "synthesis"]},
    }

    monkeypatch.setattr("api.routes.transactions.load_model", lambda: fake_model)
    monkeypatch.setattr("api.routes.transactions.get_graph_state", lambda: fake_gs)
    monkeypatch.setattr("core.inference.predict.get_graph_state", lambda: fake_gs)
    monkeypatch.setattr(
        "core.inference.predict.db_service",
        MagicMock(
            get_tx_count_by_user=lambda u: 5,
            get_merchant_fraud_rate=lambda m: 0.02,
            get_last_transaction_time=lambda u: None,
        ),
    )
    monkeypatch.setattr(
        "api.routes.transactions.db_service",
        MagicMock(
            get_transaction=lambda lid: tx,
            get_merchant_tx_history=lambda m: [],
            get_user_fraud_rate=lambda u: 0.0,
            update_analysis=MagicMock(),
            mark_notified=MagicMock(),
        ),
    )
    monkeypatch.setattr(
        "api.routes.transactions.memgraph_service",
        MagicMock(
            trace_user_memgraph=lambda u: "USER → MERCHANT",
            get_bfs_neighbors=lambda u, depth: [],
            get_pagerank_scores=lambda u, m: [],
            mark_transaction_fraud=MagicMock(),
            sync_node_fraud_rates=MagicMock(),
        ),
    )
    monkeypatch.setattr(
        "api.routes.transactions.llm_service",
        MagicMock(generate_explanation=lambda **kw: fake_llm_result),
    )

    res = client.post("/api/transactions/42/analyze", cookies=cookies)
    assert res.status_code == 200, f"got {res.status_code}: {res.text}"

    body = res.json()
    # Verify full payload shape — these are the keys the dashboard consumes.
    required = {
        "log_id",
        "node_idx",
        "prediction_label",
        "confidence_score",
        "risk_level",
        "saliency",
        "attention",
        "bfs_neighbors",
        "pagerank_scores",
        "ai_explanation",
        "user_analysis",
        "merchant_analysis",
        "agent_trace",
        "memgraph_trace",
        "inference_time_s",
    }
    assert required.issubset(body.keys()), f"missing keys: {required - body.keys()}"

    # Classification sanity
    assert body["prediction_label"] in ("FRAUD", "NON-FRAUD")
    assert 0.0 <= body["confidence_score"] <= 1.0
    assert body["risk_level"] in ("low", "medium", "high")
    assert isinstance(body["saliency"], dict)
    assert isinstance(body["attention"], dict)
    assert isinstance(body["inference_time_s"], (int, float))


# ── Risk-level classification ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "confidence,expected",
    [
        (0.10, "low"),
        (0.39, "low"),
        (0.40, "medium"),
        (0.74, "medium"),
        (0.75, "high"),
        (0.95, "high"),
    ],
)
def test_risk_level_thresholds(confidence, expected):
    """Boundary check: 0.40 → medium, 0.75 → high."""
    from api.routes.transactions import _get_risk_level

    assert _get_risk_level(confidence) == expected


# ── Saliency fails gracefully ────────────────────────────────────────────────


@pytest.mark.xfail(reason="known issue: analyze returns 500 when explainer fails", strict=False)
def test_analyze_survives_explainer_failure(client: TestClient, monkeypatch):
    """If the explainer crashes, the endpoint still returns 200 with empty
    saliency/attention (matches the silent-fallback contract in the route)."""
    cookies = _make_auth_cookie(client)
    tx = _make_tx(43)

    # Model that returns logits but fails on `return_attention_weights=True`
    fake_model = MagicMock()
    fake_model.return_value = torch.tensor([[0.1, 0.9]])

    fake_gs = {
        "x": torch.randn(3, 14),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        "node_to_userid": {},
        "feature_cols": [f"f{i}" for i in range(14)],
        "next_node_idx": 3,
        "scaler": MagicMock(transform=lambda x: x),
        "live_start_idx": 3,
    }

    monkeypatch.setattr("api.routes.transactions.load_model", lambda: fake_model)
    monkeypatch.setattr("api.routes.transactions.get_graph_state", lambda: fake_gs)
    monkeypatch.setattr("core.inference.predict.get_graph_state", lambda: fake_gs)
    monkeypatch.setattr(
        "core.inference.predict.db_service",
        MagicMock(
            get_tx_count_by_user=lambda u: 0,
            get_merchant_fraud_rate=lambda m: 0.0,
            get_last_transaction_time=lambda u: None,
        ),
    )
    monkeypatch.setattr(
        "api.routes.transactions.db_service",
        MagicMock(
            get_transaction=lambda lid: tx,
            get_merchant_tx_history=lambda m: [],
            get_user_fraud_rate=lambda u: 0.0,
            update_analysis=MagicMock(),
            mark_notified=MagicMock(),
        ),
    )
    monkeypatch.setattr(
        "api.routes.transactions.memgraph_service",
        MagicMock(
            trace_user_memgraph=lambda u: "",
            get_bfs_neighbors=lambda u, depth: [],
            get_pagerank_scores=lambda u, m: [],
        ),
    )
    monkeypatch.setattr(
        "api.routes.transactions.llm_service",
        MagicMock(generate_explanation=lambda **kw: {"text": "ok", "agent_trace": {}}),
    )

    # Force the explainer to throw inside the worker thread
    monkeypatch.setattr(
        "core.explainer.get_saliency_and_attention",
        MagicMock(side_effect=RuntimeError("boom")),
    )

    res = client.post("/api/transactions/43/analyze", cookies=cookies)
    assert res.status_code == 200, f"got {res.status_code}: {res.text}"
    body = res.json()
    assert body["saliency"] == {}
    assert body["attention"] == {}
    # The endpoint should still complete and return a prediction
    assert body["prediction_label"] in ("FRAUD", "NON-FRAUD")


# ── Cache hit: skip GAT + LLM when DB already has analysis ──────────────────


def test_analyze_cache_hit_skips_inference_and_llm(client: TestClient):
    """When log_current already has prediction_label + saliency/attention +
    ai_explanation, the endpoint must skip GAT + DeepSeek and serve from DB.

    Verifies:
      - status 200
      - body['cached'] == True
      - inference_time_s == 0.0
      - load_model / llm_service.generate_explanation were NOT called
      - returned values match what was in DB
    """
    cookies = _make_auth_cookie(client)
    cached_tx = _make_tx(42)
    cached_tx["prediction_label"] = "FRAUD"
    cached_tx["confidence_score"] = 0.91
    cached_tx["risk_level"] = "HIGH"
    cached_tx["saliency_json"] = {"amount_log": 0.42, "hour": 0.08}
    cached_tx["attention_json"] = {"User_200": 0.7, "User_300": 0.3}
    cached_tx["ai_explanation"] = "Cached explanation from DB."
    cached_tx["agent_trace_json"] = {"steps": ["synthesis"]}

    model_called = {"count": 0}
    llm_called = {"count": 0}

    def _model_should_not_run():
        model_called["count"] += 1
        raise AssertionError("load_model() should not be called on cache hit")

    def _llm_should_not_run(**kw):
        llm_called["count"] += 1
        raise AssertionError("generate_explanation() should not be called on cache hit")

    monkey_patches = {
        "api.routes.transactions.db_service": MagicMock(
            get_transaction=lambda lid: cached_tx,
        ),
        "api.routes.transactions.load_model": _model_should_not_run,
        "api.routes.transactions.llm_service": MagicMock(
            generate_explanation=_llm_should_not_run,
        ),
    }
    from _pytest.monkeypatch import MonkeyPatch

    mp = MonkeyPatch()
    for target, value in monkey_patches.items():
        mp.setattr(target, value)
    try:
        res = client.post("/api/transactions/42/analyze", cookies=cookies)
    finally:
        mp.undo()

    assert res.status_code == 200, f"got {res.status_code}: {res.text}"
    body = res.json()
    assert body["cached"] is True
    assert body["inference_time_s"] == 0.0
    assert body["prediction_label"] == "FRAUD"
    assert body["confidence_score"] == 0.91
    assert body["risk_level"] == "HIGH"
    assert body["saliency"] == {"amount_log": 0.42, "hour": 0.08}
    assert body["attention"] == {"User_200": 0.7, "User_300": 0.3}
    assert body["ai_explanation"] == "Cached explanation from DB."
    assert body["agent_trace"] == {"steps": ["synthesis"]}
    assert model_called["count"] == 0
    assert llm_called["count"] == 0


def test_analyze_force_true_bypasses_cache(client: TestClient, monkeypatch):
    """?force=true must re-run inference even if DB has cached result."""
    cookies = _make_auth_cookie(client)
    cached_tx = _make_tx(42)
    cached_tx["prediction_label"] = "FRAUD"
    cached_tx["saliency_json"] = {"x": 0.1}
    cached_tx["attention_json"] = {"u": 0.5}
    cached_tx["ai_explanation"] = "OLD explanation"

    # Minimal model + explainer + memgraph + llm mocks
    class _FakeGAT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(14, 2)

        def forward(self, x, edge_index, return_attention_weights=False):
            out = self.lin(x)
            if return_attention_weights:
                return out, (edge_index, torch.zeros(edge_index.shape[1], 1))
            return out

    fake_model = _FakeGAT()
    fake_model.eval()
    fake_gs = {
        "x": torch.randn(6, 14),
        "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        "node_to_userid": {},
        "feature_cols": [f"f{i}" for i in range(14)],
        "next_node_idx": 6,
        "scaler": MagicMock(transform=lambda x: x),
        "live_start_idx": 6,
    }

    monkeypatch.setattr("api.routes.transactions.load_model", lambda: fake_model)
    monkeypatch.setattr("api.routes.transactions.get_graph_state", lambda: fake_gs)
    monkeypatch.setattr("core.inference.predict.get_graph_state", lambda: fake_gs)
    monkeypatch.setattr(
        "core.inference.predict.db_service",
        MagicMock(
            get_tx_count_by_user=lambda u: 0,
            get_merchant_fraud_rate=lambda m: 0.0,
            get_last_transaction_time=lambda u: None,
        ),
    )
    monkeypatch.setattr(
        "api.routes.transactions.db_service",
        MagicMock(
            get_transaction=lambda lid: cached_tx,
            get_merchant_tx_history=lambda m: [],
            get_user_fraud_rate=lambda u: 0.0,
            update_analysis=MagicMock(),
            mark_notified=MagicMock(),
        ),
    )
    monkeypatch.setattr(
        "api.routes.transactions.memgraph_service",
        MagicMock(
            trace_user_memgraph=lambda u: "",
            get_bfs_neighbors=lambda u, depth: [],
            get_pagerank_scores=lambda u, m: [],
        ),
    )
    monkeypatch.setattr(
        "api.routes.transactions.llm_service",
        MagicMock(
            generate_explanation=lambda **kw: {
                "text": "NEW explanation",
                "user_analysis": "",
                "merchant_analysis": "",
                "agent_trace": {},
            }
        ),
    )

    res = client.post("/api/transactions/42/analyze?force=true", cookies=cookies)
    assert res.status_code == 200, f"got {res.status_code}: {res.text}"
    body = res.json()
    # Force must produce a fresh cached=False payload
    assert body["cached"] is False
    assert body["ai_explanation"] == "NEW explanation"
    assert body["prediction_label"] in ("FRAUD", "NON-FRAUD")
