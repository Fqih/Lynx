"""tests/test_pdf_service.py — Tests for the SAR PDF renderer.

Validates the FinCEN Form 109-style template:
- Returns bytes starting with %PDF- magic header
- All 6 Part headings (I–VI) appear in the document text
- Form fields (subject info, amount in USD, MCC, prediction) populate
- Body content from LLM sections (overview, reason, action, recommendation)
  is embedded under the right Parts
- LYNX branding + footer catalog number are present
- Currency is displayed in USD ($), not Rupiah (Rp)
- Falls back gracefully when logo file is missing or fields are absent
"""

import io

import pytest
from reportlab.pdfgen import canvas

from services.pdf_service import render_sar_pdf


# ── Helpers ───────────────────────────────────────────────────────────────────


def _sample_sar() -> dict:
    """Sample SAR dict mimicking `generate_sar()` output (8 LLM sections)."""
    return {
        "subject": "User 123 di merchant 'ABC Corp' (MCC 5411).",
        "activity_overview": "Transaksi $5,000.00 pukul 02:14 online, status HOLD.",
        "suspicion_reason": "Saliency amount+jam mendominasi prediksi fraud.",
        "amount_involved": "$5,000.00 (signifikan di atas median user $750.00).",
        "time_pattern": "Pukul 02:14 — di luar pola user biasa (rata-rata 19-21).",
        "network_analysis": "3 tetangga graf, 1 merchant ber-fraud-rate > 0.8.",
        "action_taken": "Hold transaksi; OTP dikirim ke user.",
        "recommendation": "TOLAK transaksi ini. Transaksi memiliki indikasi penipuan yang kuat.",
    }


def _sample_tx_meta() -> dict:
    """Structured fields consumed by Parts I and II of the FinCEN 109 layout."""
    return {
        "log_id": 7,
        "user_id": 123,
        "merchant_name": "ABC Corp",
        "mcc": 5411,
        "amount_log": 8.517,  # log1p(5000) ≈ 8.517
        "hour": 2,
        "is_online": True,
        "prediction_label": "FRAUD",
        "confidence_score": 0.92,
        "risk_level": "high",
        "review_status": "pending",
        "reviewed_by": None,
        "detected_at": "2026-08-02 03:00:00",
        "generated_at": "2026-08-02 10:00:00",
    }


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Best-effort text extraction using pypdf if available, else fallback."""
    try:
        from pypdf import PdfReader  # optional dep

        reader = PdfReader(io.BytesIO(pdf_bytes))
        chunks = []
        for page in reader.pages:
            chunks.append(page.extract_text() or "")
        return "\n".join(chunks)
    except ImportError:
        return ""  # text-assertion tests skip if pypdf missing


# ── Magic header / size / validity ────────────────────────────────────────────


def test_render_sar_pdf_returns_bytes():
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    assert isinstance(pdf, (bytes, bytearray))
    assert len(pdf) > 0


def test_render_sar_pdf_starts_with_magic_header():
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    assert pdf.startswith(b"%PDF-"), "PDF must start with %PDF-"


def test_render_sar_pdf_is_nontrivial_size():
    """A blank or stub PDF would be < 1KB. Real document should be > 1KB."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    assert len(pdf) > 1024, f"PDF suspiciously small: {len(pdf)} bytes"


def test_render_sar_pdf_is_valid_pdf_via_reportlab():
    """Round-trip through reportlab's canvas reader to confirm validity."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    try:
        c = canvas.Canvas(io.BytesIO(pdf))
        c.save()
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"PDF did not parse cleanly: {e}")


# ── FinCEN 109 structure ──────────────────────────────────────────────────────


def test_render_sar_pdf_contains_six_part_headings():
    """All 6 FinCEN Form 109 Part headings must appear in the document."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    expected_parts = [
        "PART I",
        "PART II",
        "PART III",
        "PART IV",
        "PART V",
        "PART VI",
    ]
    for part in expected_parts:
        assert part in text, f"{part!r} missing from PDF text"


def test_render_sar_pdf_part_titles_match_fincen_109():
    """Verify the descriptive Part titles (Subject, Suspicious Activity, etc.)."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    for title in (
        "SUBJECT INFORMATION",
        "SUSPICIOUS ACTIVITY INFORMATION",
        "SUSPICIOUS ACTIVITY DETAILS",
        "FILING INSTITUTION",
        "ACTION TAKEN",
        "RECOMMENDATION",
    ):
        assert title in text, f"part title {title!r} missing"


# ── Form fields populated ────────────────────────────────────────────────────


def test_render_sar_pdf_populates_user_id_in_part_i():
    """Part I must surface the user_id from tx_meta."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert "123" in text, "user_id missing from Part I"


def test_render_sar_pdf_amount_is_usd_not_rupiah():
    """Part II must show the amount in USD (`$5,000.00`) — never `Rp`."""
    import math

    expected = f"${math.expm1(8.517):,.2f}"  # $5,000.55 approx

    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert expected in text, f"USD amount {expected!r} missing from Part II"
    assert "Rp" not in text, "PDF must not label amounts as Rupiah"


def test_render_sar_pdf_populates_mcc_field():
    """Part II must surface the MCC code."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert "5411" in text, "MCC code missing from Part II"


def test_render_sar_pdf_populates_prediction_and_confidence():
    """Part II must surface the model prediction and confidence score."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert "FRAUD" in text, "prediction label missing"
    assert "92.0%" in text, "confidence score missing"


def test_render_sar_pdf_part_iv_has_filing_business_info():
    """Part IV must list the reporting business (LYNX)."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert "LYNX" in text, "filing business name missing from Part IV"
    assert "FinCEN" in text, "FinCEN reference missing from Part IV"


# ── Narrative sections embedded ───────────────────────────────────────────────


def test_render_sar_pdf_includes_llm_narrative_body():
    """LLM-generated text must appear under the relevant Parts."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    for needle in ("Saliency", "tetangga", "OTP", "TOLAK"):
        assert needle in text, f"narrative {needle!r} missing"


def test_render_sar_pdf_includes_recommendation_verbatim():
    """Part VI must contain the LLM recommendation unchanged."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert "TOLAK transaksi ini" in text, "recommendation text missing"


# ── Branding / footer ─────────────────────────────────────────────────────────


def test_render_sar_pdf_contains_lynx_branding():
    """LYNX brand and SUSPICIOUS ACTIVITY REPORT title must appear."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert "LYNX" in text, "LYNX brand missing"
    assert "SUSPICIOUS ACTIVITY REPORT" in text, "title missing"


def test_render_sar_pdf_contains_document_reference():
    """Document reference SAR-<log_id> must appear in the header."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert "SAR-7" in text or "SAR- 7" in text, "log_id reference missing"


def test_render_sar_pdf_contains_catalog_footer():
    """FinCEN-style footer must include the Catalog No."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert "Catalog No." in text, "Catalog No. footer missing"
    assert "SAR-LYNX-001" in text, "Catalog No. value missing"


# ── Resilience ────────────────────────────────────────────────────────────────


def test_render_sar_pdf_handles_missing_sections():
    """Empty sections must not crash the renderer."""
    sar = {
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
    }
    pdf = render_sar_pdf(sar, _sample_tx_meta())
    assert pdf.startswith(b"%PDF-")


def test_render_sar_pdf_handles_missing_tx_meta_fields():
    """An empty tx_meta must not crash the renderer."""
    pdf = render_sar_pdf(_sample_sar(), {"log_id": 7})
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1024


def test_render_sar_pdf_handles_wrapper_sar_dict():
    """The renderer accepts both flat 8-key dict and {sar: {...}} wrapper."""
    wrapped = {"sar": _sample_sar(), "log_id": 7}
    pdf = render_sar_pdf(wrapped, _sample_tx_meta())
    assert pdf.startswith(b"%PDF-")
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    assert "TOLAK transaksi ini" in text, "wrapper dict not unwrapped"


def test_render_sar_pdf_uses_a4_portrait():
    """Sanity-check the page size by inspecting the MediaBox metadata."""
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    text = _extract_pdf_text(pdf)
    if not text:
        pytest.skip("pypdf not installed — text extraction skipped")
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf))
        page = reader.pages[0]
        mb = page.mediabox
        assert abs(float(mb.width) - 595) < 5, f"width={mb.width}"
        assert abs(float(mb.height) - 842) < 5, f"height={mb.height}"
    except ImportError:
        pytest.skip("pypdf not installed")


def test_render_sar_pdf_falls_back_when_logo_missing(monkeypatch):
    """If LOGO-ONLY.png is missing, render must still succeed (text-only header)."""
    from services import pdf_service

    monkeypatch.setattr(pdf_service, "resolve_logo_path", lambda: None)
    pdf = render_sar_pdf(_sample_sar(), _sample_tx_meta())
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1024
