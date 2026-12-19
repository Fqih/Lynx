"""services/pdf_service.py — Render a SAR PDF using the FinCEN Form 109 template.

Layout follows FinCEN Form 109 (Suspicious Activity Report by Money
Services Business), adapted to a single-transaction fraud case:

  ┌──────────────────────────────────────────────────────────────┐
  │  [LOGO]  LYNX                                                 │
  │          Agentic XAI Fraud Detection System                    │
  │  ─────────────────────────────────────────────────────────────  │
  │                 SUSPICIOUS ACTIVITY REPORT                     │
  │     Document reference: SAR-<log_id> | Generated: <date>      │
  │                                                               │
  │  PART I — SUBJECT INFORMATION                                 │
  │    Individual / Entity: U_<user_id>                            │
  │    Account Type: Cardholder                                   │
  │    Activity Type: <online / offline>                          │
  │                                                               │
  │  PART II — SUSPICIOUS ACTIVITY INFORMATION                    │
  │    Date of Activity: <YYYY-MM-DD HH:MM>                       │
  │    Amount in USD: $X,XXX.XX                                   │
  │    Total Suspicious Amount: $X,XXX.XX                         │
  │    Merchant Category Code: <MCC>                              │
  │    <narrative: activity_overview + amount_involved>           │
  │                                                               │
  │  PART III — SUSPICIOUS ACTIVITY DETAILS                       │
  │    <narrative: suspicion_reason + network_analysis>           │
  │                                                               │
  │  PART IV — REPORTING BUSINESS                                 │
  │    Legal Name: LYNX — Agentic XAI Fraud Detection System      │
  │    ...                                                        │
  │                                                               │
  │  PART V — ACTION TAKEN                                        │
  │    <narrative: action_taken>                                  │
  │                                                               │
  │  PART VI — RECOMMENDATION                                     │
  │    <recommendation paragraph>                                 │
  │                                                               │
  │  ─────────────────────────────────────────────────────────────  │
  │  Catalog No. SAR-LYNX-001         Rev. 2026-08      Page X of Y│
  └──────────────────────────────────────────────────────────────┘

The LLM still emits 8 free-form sections (subject, activity_overview,
suspicion_reason, amount_involved, time_pattern, network_analysis,
action_taken, recommendation) — this renderer reorganizes them into the
6 FinCEN 109 Parts and pulls structured fields (date, amount, MCC,
prediction, confidence, user_id) directly from `tx_meta`. Currency is
USD throughout (`$1,234.56`) because the IBM credit-card source dataset is
denominated in US dollars.
"""

from __future__ import annotations

import io
import math
import os
from datetime import datetime
from typing import Any, Optional

from reportlab.lib.colors import HexColor, black, grey
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ── Project-root resolution ───────────────────────────────────────────────────

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
_LOGO_CANDIDATES = (
    os.path.join(_PROJECT_ROOT, "static", "public", "LOGO-ONLY.png"),
    os.path.join(_PROJECT_ROOT, "static", "public", "Logo-icon-tab.png"),
)


def resolve_logo_path() -> Optional[str]:
    """Return absolute path to the first readable logo file, or None."""
    for p in _LOGO_CANDIDATES:
        if os.path.isfile(p) and os.access(p, os.R_OK):
            return p
    return None


# ── Number helpers ────────────────────────────────────────────────────────────


def _format_usd(value: float | None) -> str:
    """Format a raw USD number as `$1,234.56` (US thousands separator).

    Returns "—" for None / non-numeric inputs so the field never renders
    blank or crashes the renderer.
    """
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"${v:,.2f}"


def _amount_from_log1p(amount_log: float | None) -> Optional[float]:
    """Reverse the log1p transform stored in `log_current.amount_log`.

    Returns None when the input is missing or non-numeric so the caller
    can fall back to "—" instead of crashing.
    """
    if amount_log is None:
        return None
    try:
        return round(math.expm1(float(amount_log)), 2)
    except (TypeError, ValueError):
        return None


def _format_pct(value: float | None, digits: int = 1) -> str:
    """Format a 0..1 fraction as a percentage string (`78.3%`)."""
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def _format_hour(hour: Any) -> str:
    """Format a 0..23 hour as `HH:00` for readability in the form."""
    if hour is None:
        return "—"
    try:
        h = int(hour)
        if 0 <= h <= 23:
            return f"{h:02d}:00"
    except (TypeError, ValueError):
        pass
    return str(hour)


def _format_date(value: str | datetime | None) -> str:
    """Format a date/datetime for the form (`YYYY-MM-DD HH:MM`)."""
    if not value:
        return "—"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    try:
        return datetime.fromisoformat(str(value).replace(" ", "T")).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(value)


# ── LLM section resolution ────────────────────────────────────────────────────


def _resolve_section_body(sar: dict, *keys: str) -> str:
    """Look up a section body from the SAR dict.

    Accepts both lowercase-with-underscores (`activity_overview`) and
    friendly labels (`Activity Overview`). Returns empty string when no
    candidate is present so the renderer never crashes on missing fields.
    """
    inner: dict = {}
    if isinstance(sar.get("sar"), dict):
        inner = sar["sar"]
    candidates: list[dict] = [sar]
    if inner:
        candidates.append(inner)

    for key in keys:
        for src in candidates:
            value = src.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


# ── Styles ────────────────────────────────────────────────────────────────────


def _build_styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "brand": ParagraphStyle(
            "brand",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            textColor=HexColor("#0F1629"),
        ),
        "tagline": ParagraphStyle(
            "tagline",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=11,
            textColor=grey,
        ),
        "title": ParagraphStyle(
            "title",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            alignment=1,  # CENTER
            textColor=HexColor("#0F1629"),
        ),
        "ref": ParagraphStyle(
            "ref",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            alignment=1,
            textColor=grey,
        ),
        "part_head": ParagraphStyle(
            "part_head",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=HexColor("#0F1629"),
            spaceBefore=10,
            spaceAfter=4,
            borderPadding=4,
        ),
        "field_label": ParagraphStyle(
            "field_label",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=HexColor("#0F1629"),
        ),
        "field_value": ParagraphStyle(
            "field_value",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=black,
        ),
        "narrative_head": ParagraphStyle(
            "narrative_head",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=11,
            textColor=HexColor("#0F1629"),
            spaceBefore=4,
            spaceAfter=2,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            alignment=4,  # JUSTIFY
            textColor=black,
        ),
        "footer": ParagraphStyle(
            "footer",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7,
            leading=9,
            textColor=grey,
        ),
        "signature": ParagraphStyle(
            "signature",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=black,
            spaceBefore=12,
        ),
    }


# ── Letterhead header (LYNX — unchanged from previous version) ───────────────


def _header_table(styles: dict) -> Table:
    """Letterhead row: logo on left, LYNX + tagline on right."""
    logo_path = resolve_logo_path()
    left_cell = ""
    if logo_path:
        try:
            from reportlab.lib.utils import ImageReader

            reader = ImageReader(logo_path)
            iw, ih = reader.getSize()
            target_h = 50.0
            target_w = float(iw) * (target_h / float(ih))
            left_cell = Image(logo_path, width=target_w, height=target_h)
        except Exception:
            left_cell = ""

    right_cell = [
        Paragraph("LYNX", styles["brand"]),
        Paragraph("Agentic XAI Fraud Detection System", styles["tagline"]),
    ]

    tbl = Table([[left_cell, right_cell]], colWidths=[1.0 * inch, 5.5 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (0, 0), "LEFT"),
                ("ALIGN", (1, 0), (1, 0), "LEFT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    return tbl


# ── Field table helper ────────────────────────────────────────────────────────


def _field_row(label: str, value: str, styles: dict) -> Table:
    """Single form-field row: bold label on the left, value on the right.

    The dotted line is a single-cell paragraph containing leader dots so
    the value sits flush-right like a real FinCEN 109 input line.
    """
    label_p = Paragraph(label.upper(), styles["field_label"])
    value_p = Paragraph(value or "—", styles["field_value"])
    tbl = Table([[label_p, value_p]], colWidths=[2.4 * inch, 4.1 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ("LINEBELOW", (0, 0), (-1, 0), 0.3, grey),
            ]
        )
    )
    return tbl


# ── Part renderers ────────────────────────────────────────────────────────────


def _render_part_1_subject(styles: dict, tx_meta: dict) -> list:
    """Part I — Subject Information (structured form fields)."""
    user_id = tx_meta.get("user_id")
    flows = [Paragraph("PART I — SUBJECT INFORMATION", styles["part_head"])]
    flows.append(
        _field_row(
            "Individual / Entity Subject",
            f"User #{user_id}" if user_id is not None else "—",
            styles,
        )
    )
    flows.append(
        _field_row(
            "Account / Identifier Type",
            "Cardholder account",
            styles,
        )
    )
    flows.append(
        _field_row(
            "Activity Channel",
            "Online" if tx_meta.get("is_online") else "Offline / Card-present",
            styles,
        )
    )
    flows.append(
        _field_row(
            "Subject Risk Level",
            (tx_meta.get("risk_level") or "—").upper(),
            styles,
        )
    )
    return flows


def _render_part_2_activity(styles: dict, tx_meta: dict, sar: dict) -> list:
    """Part II — Suspicious Activity Information (fields + narrative)."""
    flows = [Paragraph("PART II — SUSPICIOUS ACTIVITY INFORMATION", styles["part_head"])]
    flows.append(
        _field_row(
            "Date of Activity",
            _format_date(tx_meta.get("detected_at") or tx_meta.get("generated_at")),
            styles,
        )
    )
    flows.append(
        _field_row(
            "Time of Activity (HH:MM)",
            _format_hour(tx_meta.get("hour")),
            styles,
        )
    )
    flows.append(
        _field_row(
            "Amount in USD",
            _format_usd(_amount_from_log1p(tx_meta.get("amount_log"))),
            styles,
        )
    )
    flows.append(
        _field_row(
            "Merchant Category Code (MCC)",
            str(tx_meta.get("mcc") or "—"),
            styles,
        )
    )
    flows.append(
        _field_row(
            "Merchant Name",
            str(tx_meta.get("merchant_name") or "—"),
            styles,
        )
    )
    flows.append(
        _field_row(
            "Model Prediction",
            str(tx_meta.get("prediction_label") or "—").upper(),
            styles,
        )
    )
    flows.append(
        _field_row(
            "Confidence Score",
            _format_pct(tx_meta.get("confidence_score")),
            styles,
        )
    )

    # Narrative: combine activity_overview + amount_involved + time_pattern
    overview = _resolve_section_body(sar, "activity_overview", "Activity Overview")
    amount = _resolve_section_body(sar, "amount_involved", "Amount Involved")
    time = _resolve_section_body(sar, "time_pattern", "Time Pattern")
    narrative = "\n\n".join(filter(None, (overview, amount, time)))
    if narrative:
        flows.append(Paragraph("Activity Narrative", styles["narrative_head"]))
        flows.append(Paragraph(narrative or "—", styles["body"]))
    return flows


def _render_part_3_details(styles: dict, sar: dict) -> list:
    """Part III — Suspicious Activity Details (narrative only)."""
    flows = [Paragraph("PART III — SUSPICIOUS ACTIVITY DETAILS", styles["part_head"])]
    reason = _resolve_section_body(sar, "suspicion_reason", "Suspicion Reason")
    network = _resolve_section_body(sar, "network_analysis", "Network Analysis")
    narrative = "\n\n".join(filter(None, (reason, network)))
    if narrative:
        flows.append(Paragraph(narrative or "—", styles["body"]))
    else:
        flows.append(Paragraph("—", styles["body"]))
    return flows


def _render_part_4_reporting_business(styles: dict) -> list:
    """Part IV — Reporting Business (static Lynx info)."""
    flows = [Paragraph("PART IV — FILING INSTITUTION", styles["part_head"])]
    flows.append(
        _field_row(
            "Legal Name",
            "LYNX — Agentic XAI Fraud Detection System",
            styles,
        )
    )
    flows.append(
        _field_row(
            "Filing Type",
            "Money Services Business (FinCEN-aligned)",
            styles,
        )
    )
    flows.append(
        _field_row(
            "Form Reference",
            "FinCEN Form 109 (SAR-MSB) — adapted",
            styles,
        )
    )
    flows.append(
        _field_row(
            "System / Model",
            "GAT (Graph Attention Network) + DeepSeek Agentic XAI",
            styles,
        )
    )
    flows.append(
        _field_row(
            "Filing Jurisdiction",
            "Republic of Indonesia",
            styles,
        )
    )
    return flows


def _render_part_5_action(styles: dict, sar: dict, tx_meta: dict) -> list:
    """Part V — Action Taken (LLM action_taken + review status)."""
    flows = [Paragraph("PART V — ACTION TAKEN", styles["part_head"])]
    flows.append(
        _field_row(
            "System Action",
            "HOLD"
            if tx_meta.get("review_status") in (None, "pending")
            else tx_meta.get("review_status").upper(),
            styles,
        )
    )
    flows.append(
        _field_row(
            "Reviewer",
            tx_meta.get("reviewed_by") or "Pending",
            styles,
        )
    )

    action = _resolve_section_body(sar, "action_taken", "Action Taken")
    if action:
        flows.append(Paragraph("Action Narrative", styles["narrative_head"]))
        flows.append(Paragraph(action or "—", styles["body"]))
    return flows


def _render_part_6_recommendation(styles: dict, sar: dict) -> list:
    """Part VI — Recommendation (the LLM's single-sentence verdict)."""
    flows = [Paragraph("PART VI — RECOMMENDATION", styles["part_head"])]
    recommendation = _resolve_section_body(
        sar,
        "recommendation",
        "Recommendation",
    )
    if recommendation:
        flows.append(Paragraph(recommendation, styles["body"]))
    else:
        flows.append(Paragraph("—", styles["body"]))
    return flows


# ── Footer canvas (Catalog No. + Rev + page number) ──────────────────────────


def _draw_footer(canvas, doc):
    """FinCEN-style footer: Catalog No. (left) | Rev. (center) | Page X of Y (right).

    Drawn on every page via SimpleDocTemplate's onPage callback. We render
    `Page X of ?` rather than the exact page count to keep the renderer
    single-pass — exact counts require a two-pass build that re-renders
    the whole document to learn the page count.
    """
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(grey)

    page_w, _page_h = A4
    y = 0.45 * inch

    canvas.drawString(1.0 * inch, y, "Catalog No. SAR-LYNX-001")
    canvas.drawCentredString(page_w / 2.0, y, "Rev. 2026-08")
    canvas.drawRightString(page_w - 1.0 * inch, y, f"Page {doc.page} of ?")
    canvas.restoreState()


# ── Public entrypoint ─────────────────────────────────────────────────────────


def render_sar_pdf(sar: dict, tx_meta: dict) -> bytes:
    """Render the SAR as a FinCEN 109-formatted PDF byte string.

    Parameters
    ----------
    sar : dict
        Either the flat 8-key SAR dict from `generate_sar()`, or a wrapper
        `{"sar": {…8 keys…}, "log_id": …}`. Unknown / missing sections are
        tolerated — they render as "—" instead of crashing.
    tx_meta : dict
        Structured fields the form pulls for Parts I and II:
        `log_id`, `user_id`, `merchant_name`, `mcc`, `amount_log` (log1p),
        `hour`, `is_online`, `prediction_label`, `confidence_score`,
        `risk_level`, `review_status`, `reviewed_by`, `detected_at`,
        `generated_at`.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1 * inch,
        rightMargin=1 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="Suspicious Activity Report",
        author="LYNX Agentic XAI Fraud Detection System",
    )

    styles = _build_styles()
    log_id = tx_meta.get("log_id", "N/A")
    generated_at = _format_date(tx_meta.get("generated_at"))

    flows: list = []

    # ── Header (kop surat — LYNX letterhead, unchanged) ───────────────────────
    flows.append(_header_table(styles))
    flows.append(Spacer(1, 6))
    flows.append(HRFlowable(width="100%", thickness=0.8, color=HexColor("#0F1629")))
    flows.append(Spacer(1, 8))
    flows.append(Paragraph("SUSPICIOUS ACTIVITY REPORT", styles["title"]))
    flows.append(
        Paragraph(
            f"Document reference: SAR-{log_id}  |  Generated: {generated_at}",
            styles["ref"],
        )
    )
    flows.append(Spacer(1, 8))

    # ── Parts I–VI (FinCEN 109 layout) ────────────────────────────────────────
    flows.extend(_render_part_1_subject(styles, tx_meta))
    flows.extend(_render_part_2_activity(styles, tx_meta, sar))
    flows.extend(_render_part_3_details(styles, sar))
    flows.extend(_render_part_4_reporting_business(styles))
    flows.extend(_render_part_5_action(styles, sar, tx_meta))
    flows.extend(_render_part_6_recommendation(styles, sar))

    # ── Signature line (kept for reviewer hand-off) ───────────────────────────
    flows.append(Spacer(1, 10))
    flows.append(HRFlowable(width="60%", thickness=0.5, color=grey))
    flows.append(
        Paragraph(
            "Reviewed by: ______________________________     Date: ______________",
            styles["signature"],
        )
    )

    doc.build(flows, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return buf.getvalue()
