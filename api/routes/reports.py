"""api/routes/reports.py — SAR endpoints (generate, fetch, export PDF).

Three endpoints, all under /api/reports/{log_id}/{action}:
  POST /api/reports/{log_id}         generate SAR (on-demand) and persist
  GET  /api/reports/{log_id}         fetch existing SAR (or 404)
  GET  /api/reports/{log_id}/pdf     render PDF on the fly and stream

Behavior:
  - 400 if transaction has no ai_explanation yet
  - 404 if log_id not found / no SAR yet
  - 502 if LLM call fails (row written with status='failed')
  - 500 if PDF renderer crashes
  - Generate is idempotent (UPSERT in db_service)
"""

from __future__ import annotations

import traceback
from datetime import datetime

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from services import db_service
from services.sar_service import generate_sar
from services.pdf_service import render_sar_pdf


router = APIRouter(prefix="/reports", tags=["reports"])


@router.post("/{log_id}")
async def generate_sar_endpoint(log_id: int):
    """Generate a FinCEN-style SAR for the given transaction and persist it."""
    try:
        tx = db_service.get_transaction(log_id)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Gagal query transaksi: {type(e).__name__}: {e}",
        )
    if tx is None:
        raise HTTPException(status_code=404, detail="Transaksi tidak ditemukan")

    if not tx.get("ai_explanation"):
        raise HTTPException(
            status_code=400,
            detail="Jalankan analisis transaksi terlebih dahulu sebelum generate SAR.",
        )

    try:
        sar = generate_sar(tx)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        try:
            db_service.insert_sar_report(
                log_id=log_id,
                sar={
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
                status="failed",
                error_message=f"{type(e).__name__}: {e}",
            )
        except Exception:
            pass
        raise HTTPException(
            status_code=502,
            detail=f"Generate SAR gagal: {type(e).__name__}: {e}",
        )

    # If every section is empty, the LLM call failed. Persist a failed row
    # so the user can see why, and surface a 502.
    all_empty = all(not v for v in sar.values())
    if all_empty:
        try:
            db_service.insert_sar_report(
                log_id=log_id,
                sar={k: "" for k in sar.keys()},
                status="failed",
                error_message="LLM call returned no SAR content",
            )
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"Gagal simpan failed-row: {type(e).__name__}: {e}",
            )
        raise HTTPException(
            status_code=502,
            detail="Generate SAR gagal — model tidak mengembalikan konten.",
        )

    try:
        report_id = db_service.insert_sar_report(log_id=log_id, sar=sar)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"DB insert SAR gagal: {type(e).__name__}: {e}",
        )

    return {
        "id": report_id,
        "log_id": log_id,
        "sar": sar,
        "status": "completed",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


@router.get("/{log_id}")
async def fetch_sar_endpoint(log_id: int):
    """Fetch the most recent SAR for the given transaction."""
    try:
        report = db_service.get_sar_report_by_log_id(log_id)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Gagal query SAR: {type(e).__name__}: {e}",
        )
    if report is None:
        raise HTTPException(status_code=404, detail="SAR belum di-generate")
    return report


@router.get("/{log_id}/pdf")
async def export_sar_pdf_endpoint(log_id: int):
    """Render the SAR as PDF and stream it as a download."""
    report = db_service.get_sar_report_by_log_id(log_id)
    if report is None:
        raise HTTPException(status_code=404, detail="SAR belum di-generate")

    if report.get("status") != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"SAR belum lengkap (status={report.get('status')}).",
        )

    sar = report.get("sar") or {}
    # The PDF renderer needs the structured tx fields for Parts I & II of
    # the FinCEN 109 form. Pull them from log_current — falls back to a
    # log_id-only dict when the transaction row no longer exists (rare).
    tx_meta = db_service.get_sar_tx_meta(log_id) or {
        "log_id": log_id,
        "generated_at": report.get("generated_at"),
    }

    try:
        pdf_bytes = render_sar_pdf(sar, tx_meta)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"PDF render error: {e}",
        )

    # Stamp the audit trail that a PDF was just generated.
    try:
        db_service.mark_sar_pdf_generated(log_id=log_id)
    except Exception:  # noqa: BLE001
        # Don't fail the download if the audit stamp fails.
        pass

    filename = f"SAR_{log_id}_{datetime.now().strftime('%Y%m%d')}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )
