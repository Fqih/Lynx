"""tests/test_sar_routes.py — Endpoint tests for /api/reports/*.

Uses FastAPI's TestClient + dependency overrides so the tests run
without a real DB or LLM. Exercises the 3 endpoints via the live
router, faking out `db_service` and `llm_service`.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes import reports as reports_routes
from services import db_service


# ── App + client fixture ──────────────────────────────────────────────────────


@pytest.fixture
def app():
    """Build a minimal FastAPI app with the reports router mounted."""
    app = FastAPI()
    app.include_router(reports_routes.router, prefix="/api")
    return app


@pytest.fixture
def client(app):
    return TestClient(app)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _fake_tx_row(log_id: int = 7) -> dict:
    return {
        "log_id": log_id,
        "user_id": 123,
        "merchant_name": "ABC Corp",
        "amount_log": 8.517,
        "time_delta_log": 0.0,
        "hour": 2,
        "day_of_week": 5,
        "is_weekend": False,
        "mcc": 5411,
        "zip": 12345,
        "is_online": True,
        "use_chip": False,
        "is_swipe": False,
        "has_error": False,
        "user_tx_count": 0,
        "merchant_fraud_rate": 0.18,
        "prediction_label": "FRAUD",
        "confidence_score": 0.92,
        "risk_level": "high",
        "ai_explanation": "Old 4-field explanation exists.",
        "saliency_json": {"amt": 0.6, "hour": 0.4},
        "attention_json": {"neighbor_a": 0.7},
        "agent_trace_json": None,
        "review_status": "pending",
        "reviewed_by": None,
        "reviewed_at": None,
        "is_notified": False,
        "detected_at": None,
    }


def _fake_sar_dict() -> dict:
    return {
        "subject": "User 123 di merchant ABC Corp",
        "activity_overview": "Transaksi $5,000.00 online",
        "suspicion_reason": "Saliency tinggi",
        "amount_involved": "$5,000.00",
        "time_pattern": "02:14",
        "network_analysis": "3 tetangga",
        "action_taken": "Hold",
        "recommendation": "TOLAK",
    }


def _fake_sar_tx_meta(log_id: int = 7) -> dict:
    """Subset of get_sar_tx_meta used by the PDF renderer."""
    return {
        "log_id": log_id,
        "user_id": 123,
        "merchant_name": "ABC Corp",
        "mcc": 5411,
        "amount_log": 8.517,
        "hour": 2,
        "is_online": True,
        "prediction_label": "FRAUD",
        "confidence_score": 0.92,
        "risk_level": "high",
        "review_status": "pending",
        "reviewed_by": None,
        "detected_at": "2026-08-02 02:14:00",
        "generated_at": "2026-08-02 10:00:00",
    }


# ── POST /api/reports/{log_id} ────────────────────────────────────────────────


def test_generate_sar_returns_200_and_full_dict(client, monkeypatch):
    monkeypatch.setattr(db_service, "get_transaction", lambda log_id: _fake_tx_row(log_id))
    monkeypatch.setattr(db_service, "insert_sar_report", lambda **kw: 99)
    monkeypatch.setattr(reports_routes, "generate_sar", lambda tx: _fake_sar_dict())

    r = client.post("/api/reports/7")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["id"] == 99
    assert body["log_id"] == 7
    assert body["sar"]["recommendation"] == "TOLAK"


def test_generate_sar_returns_404_when_tx_not_found(client, monkeypatch):
    monkeypatch.setattr(db_service, "get_transaction", lambda log_id: None)
    r = client.post("/api/reports/999")
    assert r.status_code == 404
    assert "tidak ditemukan" in r.json()["detail"].lower()


def test_generate_sar_returns_400_when_no_explanation_yet(client, monkeypatch):
    tx = _fake_tx_row()
    tx["ai_explanation"] = None  # not analyzed yet
    monkeypatch.setattr(db_service, "get_transaction", lambda log_id: tx)
    r = client.post("/api/reports/7")
    assert r.status_code == 400
    assert "analisis" in r.json()["detail"].lower()


def test_generate_sar_returns_502_when_llm_call_fails(client, monkeypatch):
    monkeypatch.setattr(db_service, "get_transaction", lambda log_id: _fake_tx_row(log_id))
    written = {}

    def _capture_insert(**kw):
        written.update(kw)
        return 0

    monkeypatch.setattr(db_service, "insert_sar_report", _capture_insert)
    monkeypatch.setattr(
        reports_routes,
        "generate_sar",
        lambda tx: {
            k: ""
            for k in (
                "subject",
                "activity_overview",
                "suspicion_reason",
                "amount_involved",
                "time_pattern",
                "network_analysis",
                "action_taken",
                "recommendation",
            )
        },
    )

    r = client.post("/api/reports/7")
    assert r.status_code == 502
    assert written["status"] == "failed"


def test_generate_sar_is_idempotent(client, monkeypatch):
    """Two successive POSTs both succeed; second call overwrites."""
    monkeypatch.setattr(db_service, "get_transaction", lambda log_id: _fake_tx_row(log_id))
    monkeypatch.setattr(db_service, "insert_sar_report", lambda **kw: 99)
    monkeypatch.setattr(reports_routes, "generate_sar", lambda tx: _fake_sar_dict())

    r1 = client.post("/api/reports/7")
    r2 = client.post("/api/reports/7")
    assert r1.status_code == 200
    assert r2.status_code == 200


# ── GET /api/reports/{log_id} ─────────────────────────────────────────────────


def test_fetch_sar_returns_existing_report(client, monkeypatch):
    sar = _fake_sar_dict()
    monkeypatch.setattr(
        db_service,
        "get_sar_report_by_log_id",
        lambda log_id: {
            "id": 99,
            "log_id": log_id,
            "sar": sar,
            "status": "completed",
            "error_message": None,
            "generated_at": "2026-08-02 10:00:00",
            "pdf_generated_at": None,
        },
    )
    r = client.get("/api/reports/7")
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == 99
    assert body["sar"]["recommendation"] == "TOLAK"


def test_fetch_sar_returns_404_when_not_found(client, monkeypatch):
    monkeypatch.setattr(db_service, "get_sar_report_by_log_id", lambda log_id: None)
    r = client.get("/api/reports/7")
    assert r.status_code == 404


# ── GET /api/reports/{log_id}/pdf ─────────────────────────────────────────────


def test_export_pdf_returns_pdf_blob(client, monkeypatch):
    sar = _fake_sar_dict()
    monkeypatch.setattr(
        db_service,
        "get_sar_report_by_log_id",
        lambda log_id: {
            "id": 99,
            "log_id": log_id,
            "sar": sar,
            "status": "completed",
            "error_message": None,
            "generated_at": "2026-08-02 10:00:00",
            "pdf_generated_at": None,
        },
    )
    monkeypatch.setattr(db_service, "get_sar_tx_meta", lambda log_id: _fake_sar_tx_meta(log_id))
    monkeypatch.setattr(db_service, "mark_sar_pdf_generated", lambda **kw: None)

    with patch("api.routes.reports.render_sar_pdf", return_value=b"%PDF-1.4\nfake"):
        r = client.get("/api/reports/7/pdf")

    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF-")
    assert r.headers["content-disposition"].startswith("attachment")
    assert "SAR_7_" in r.headers["content-disposition"]


def test_export_pdf_returns_404_when_no_sar(client, monkeypatch):
    monkeypatch.setattr(db_service, "get_sar_report_by_log_id", lambda log_id: None)
    r = client.get("/api/reports/7/pdf")
    assert r.status_code == 404


def test_export_pdf_returns_500_when_renderer_errors(client, monkeypatch):
    sar = _fake_sar_dict()
    monkeypatch.setattr(
        db_service,
        "get_sar_report_by_log_id",
        lambda log_id: {
            "id": 99,
            "log_id": log_id,
            "sar": sar,
            "status": "completed",
            "error_message": None,
            "generated_at": "2026-08-02 10:00:00",
            "pdf_generated_at": None,
        },
    )
    monkeypatch.setattr(db_service, "get_sar_tx_meta", lambda log_id: _fake_sar_tx_meta(log_id))

    def _raise(*a, **k):
        raise RuntimeError("PDF boom")

    with patch("api.routes.reports.render_sar_pdf", side_effect=_raise):
        r = client.get("/api/reports/7/pdf")
    assert r.status_code == 500


def test_export_pdf_stamps_pdf_generated_at(client, monkeypatch):
    sar = _fake_sar_dict()
    monkeypatch.setattr(
        db_service,
        "get_sar_report_by_log_id",
        lambda log_id: {
            "id": 99,
            "log_id": log_id,
            "sar": sar,
            "status": "completed",
            "error_message": None,
            "generated_at": "2026-08-02 10:00:00",
            "pdf_generated_at": None,
        },
    )
    monkeypatch.setattr(db_service, "get_sar_tx_meta", lambda log_id: _fake_sar_tx_meta(log_id))
    captured = {}

    def _capture(**kw):
        captured.update(kw)

    monkeypatch.setattr(db_service, "mark_sar_pdf_generated", _capture)

    with patch("api.routes.reports.render_sar_pdf", return_value=b"%PDF-1.4\nfake"):
        r = client.get("/api/reports/7/pdf")
    assert r.status_code == 200
    assert captured.get("log_id") == 7
