"""services/sar_service.py — Suspicious Activity Report (SAR) pipeline.

FinCEN-style 8-section SAR generated on-demand from an analyzed
transaction. The LLM is prompted to emit markdown headers like
`## SUBJECT`, `## ACTIVITY_OVERVIEW`, etc. — `_parse_sar_sections`
splits the output into the 8-key dict consumed by the PDF renderer
and the transaction-detail UI.

Architecture:
    - `SYSTEM_PROMPT_SAR_ANALYST` — fixed prompt asking for 8 sections.
    - `_parse_sar_sections(text)` — tolerant parser (case-insensitive,
      multi-level markdown headers, fallbacks to empty strings).
    - `generate_sar(tx_data)` — public entrypoint: builds the user prompt,
      calls the LLM via `_call_chat`, parses & returns the SAR dict.
"""

from __future__ import annotations

import json
import os
import re
import time
import traceback
from typing import Any

from services.llm_service import _call_chat


# ── Model selection for SAR ────────────────────────────────────────────────────
# SAR generation is structured extraction (8 fixed sections) — not a reasoning
# task. `deepseek-reasoner` (R1) tends to over-think and time out on long
# outputs, and the cost is 8× higher. `deepseek-chat` (V3) is fast (3-6s)
# and deterministic at temperature 0. Override via env if needed.
SAR_MODEL = os.getenv("DEEPSEEK_SAR_MODEL", "deepseek-chat")


def _call_with_retry(
    messages: list[dict],
    *,
    caller: str,
    log_current_id: int | None,
    max_attempts: int = 2,
) -> Any:
    """Call the LLM with one retry on transient failure.

    Always uses `deepseek-chat` (V3) — fast, deterministic, and reliable
    for the structured 8-section extraction. The previous `deepseek-reasoner`
    default regularly returned empty or timed out on long SAR outputs.

    Returns the raw SDK response or raises the last exception.
    """
    from openai import APITimeoutError, APIConnectionError, RateLimitError

    last_err: Exception | None = None
    for try_idx in range(max_attempts):
        try:
            return _call_chat(
                SAR_MODEL,
                messages,
                caller=caller,
                log_current_id=log_current_id,
            )
        except (APITimeoutError, APIConnectionError, RateLimitError) as e:
            last_err = e
            if try_idx + 1 < max_attempts:
                time.sleep(2.0 * (try_idx + 1))
        except Exception:
            # Surface other errors (auth, bad request, etc.) immediately.
            raise
    raise last_err if last_err else RuntimeError("SAR LLM call failed")


# ── 8-section contract ────────────────────────────────────────────────────────

SAR_SECTIONS: tuple[str, ...] = (
    "SUBJECT",
    "ACTIVITY_OVERVIEW",
    "SUSPICION_REASON",
    "AMOUNT_INVOLVED",
    "TIME_PATTERN",
    "NETWORK_ANALYSIS",
    "ACTION_TAKEN",
    "RECOMMENDATION",
)


SYSTEM_PROMPT_SAR_ANALYST = """
Anda analis fraud yang akan menyusun SUSPICIOUS ACTIVITY REPORT (SAR)
gaya FinCEN. Output dalam Bahasa Indonesia formal, TANPA markdown
bold/bintang/list. Maksimal 500 kata total.

MATA UANG: dataset IBM credit-card dalam USD. Tulis nominal dengan awalan
"$" dan format US (mis. "$1,412.32"). JANGAN tulis "Rp" atau format
rupiah — angka akan keliru magnitude bila dilabel rupiah.

FORMAT WAJIB — gunakan 8 section header persis seperti di bawah ini,
tiap section diikuti satu paragraf ringkas (3-5 kalimat):

## SUBJECT
Subjek: identitas user (user_id), identitas merchant (merchant_name,
MCC), tipe transaksi (online/offline), nominal.

## ACTIVITY_OVERVIEW
Ringkasan singkat aktivitas: kapan, di mana, nominal, metode pembayaran,
status approval/hold saat ini.

## SUSPICION_REASON
Alasan utama transaksi ini ditandai fraud. Sebutkan fitur saliency
teratas dan mengapa fitur tersebut mencurigakan.

## AMOUNT_INVOLVED
Nominal transaksi + perbandingan dengan pola historis user/merchant
(median, mean, max). Apakah signifikan atau wajar?

## TIME_PATTERN
Jam/hari transaksi. Apakah sesuai pola user biasa? Apakah ada pola
anomali (tengah malam, weekend, dll)?

## NETWORK_ANALYSIS
Konektivitas graph: berapa tetangga user, ada merchant/user lain yang
terkait, indikasi collusion/ring?

## ACTION_TAKEN
Tindakan yang sudah/sedang dilakukan sistem (hold, OTP, manual review,
block). Dalam bahasa tindakan nyata.

## RECOMMENDATION
Tepat satu kalimat mengikuti ATURAN REKOMENDASI di bawah. TIDAK BOLEH
ada kalimat lain.

ATURAN REKOMENDASI (WAJIB):
- prediction_label=FRAUD & confidence_score >= 0.70 ->
  "TOLAK transaksi ini. Transaksi memiliki indikasi penipuan yang kuat."
- prediction_label=FRAUD & 0.40 <= confidence_score < 0.70 ->
  "SEBAIKNYA DITOLAK. Confidence cukup tinggi, namun tidak meyakinkan
  untuk langsung menolak. Review manual diperlukan."
- prediction_label=FRAUD & confidence_score < 0.40 ->
  "SETUJI dengan catatan. Confidence rendah, indicate transaksi normal."
- prediction_label=NON-FRAUD ->
  "SETUJI transaksi ini. Transaksi terlihat normal dan tidak mencurigakan."
"""


# ── Parser ────────────────────────────────────────────────────────────────────

_SAR_HEADER_RE = re.compile(
    r"^\s*#{1,6}\s*(" + "|".join(SAR_SECTIONS) + r")\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def _empty_sar_dict() -> dict[str, str]:
    return {k.lower(): "" for k in SAR_SECTIONS}


def _parse_sar_sections(text: str) -> dict[str, str]:
    """Split SAR LLM output into 8 structured fields.

    Returns dict with keys:
        subject, activity_overview, suspicion_reason, amount_involved,
        time_pattern, network_analysis, action_taken, recommendation
    Each value is the trimmed text under that header. Missing sections
    fall back to empty string so the renderer always has a complete dict.
    Falls back to placing the whole text in `subject` if no headers are found.
    """
    if not text:
        return _empty_sar_dict()

    matches = list(_SAR_HEADER_RE.finditer(text))
    if not matches:
        # Legacy output — no headers. Treat whole thing as subject so the
        # consumer still has something to render.
        out = _empty_sar_dict()
        out["subject"] = text.strip()
        return out

    sections = _empty_sar_dict()
    key_map = {s: s.lower() for s in SAR_SECTIONS}

    # Any header line (recognized or not) cuts off the current body.
    _ANY_HEADER_RE = re.compile(r"^\s*#{1,6}\s+\S+", re.MULTILINE)

    for i, m in enumerate(matches):
        section_key = key_map[m.group(1).upper()]
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end]
        # Cut at the first unrecognized header so its body doesn't leak in.
        cut = _ANY_HEADER_RE.search(body)
        if cut:
            body = body[: cut.start()]
        body = body.strip()
        # Collapse multiple blank lines but keep single newlines for readability.
        body = re.sub(r"\n{3,}", "\n\n", body)
        sections[section_key] = body

    return sections


# ── Public entrypoint ─────────────────────────────────────────────────────────


def _resolve_amount_text(amount_log: float | None, tx: dict) -> str:
    """Format amount in log1p space back to a readable USD string.

    `log_current.amount_log` is log1p-transformed. Convert back to a
    readable USD string (`$1,234.56`) when available; otherwise fall
    back to the raw field name.

    The IBM credit-card fraud dataset is denominated in US dollars, so the SAR
    MUST use `$` (not Rp) — otherwise the figure would be mislabeled.
    """
    if amount_log is None:
        return ""
    try:
        import math

        v = math.expm1(float(amount_log))
        return f"${v:,.2f}"
    except Exception:  # noqa: BLE001
        return str(amount_log)


def generate_sar(tx_data: dict) -> dict:
    """Generate a SAR 8-section dict for the given transaction.

    `tx_data` is expected to be the row returned by `db_service.get_transaction`
    plus any analysis fields populated by `update_analysis`. Returns the
    8-key SAR dict (key names lowercased, values plain strings).

    On LLM error, returns an empty dict (all 8 keys == "") so the caller
    can still write a `status='failed'` row.
    """
    user_id = tx_data.get("user_id")
    merchant_name = tx_data.get("merchant_name", "")
    mcc = tx_data.get("mcc", "")
    amount_log = tx_data.get("amount_log")
    hour = tx_data.get("hour")
    is_online = tx_data.get("is_online")
    prediction = tx_data.get("prediction_label", "NON-FRAUD")
    confidence = tx_data.get("confidence_score", 0.0)
    user_fraud = tx_data.get("user_fraud_rate", 0.0)
    merch_fraud = tx_data.get("merchant_fraud_rate", 0.0)
    saliency = tx_data.get("saliency_json") or {}
    attention = tx_data.get("attention_json") or {}

    top_saliency = dict(sorted(saliency.items(), key=lambda x: x[1], reverse=True)[:5])
    top_attention = dict(sorted(attention.items(), key=lambda x: x[1], reverse=True)[:5])

    amount_text = _resolve_amount_text(amount_log, tx_data)

    user_prompt = (
        f"Susun SAR untuk transaksi berikut.\n\n"
        f"User ID: {user_id}\n"
        f"Merchant: {merchant_name} (MCC: {mcc})\n"
        f"Amount: {amount_text}\n"
        f"Hour: {hour} | Online: {is_online}\n"
        f"Prediction: {prediction} | Confidence: {confidence * 100:.1f}%\n"
        f"User Fraud Rate: {user_fraud * 100:.1f}%\n"
        f"Merchant Fraud Rate: {merch_fraud * 100:.1f}%\n\n"
        f"Top Saliency (magnitude kontribusi fitur):\n{json.dumps(top_saliency, indent=2)}\n\n"
        f"Top Attention (neighbor influence):\n{json.dumps(top_attention, indent=2)}\n"
    )

    try:
        response = _call_with_retry(
            [
                {"role": "system", "content": SYSTEM_PROMPT_SAR_ANALYST},
                {"role": "user", "content": user_prompt},
            ],
            caller="sar",
            log_current_id=tx_data.get("log_id"),
        )
        raw = (response.choices[0].message.content or "").strip()
        return _parse_sar_sections(raw)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"[SAR] LLM call failed: {e}")
        return _empty_sar_dict()
