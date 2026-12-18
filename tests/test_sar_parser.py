"""tests/test_sar_parser.py — Tests for SAR 8-section parser.

Mirrors the existing _parse_synthesis_sections style: 8 FinCEN-style
sections, case-insensitive headers, tolerant of markdown levels,
graceful fallback when sections are missing.
"""

from services.sar_service import _parse_sar_sections


# ── 8-section full success ────────────────────────────────────────────────────


def test_parses_all_eight_sections():
    text = """## SUBJECT
User 123 di merchant 'ABC Corp'.

## ACTIVITY_OVERVIEW
Transaksi Rp 5jt pukul 02:14 online.

## SUSPICION_REASON
Saliency amount+jam dominan.

## AMOUNT_INVOLVED
Rp 5.000.000 (signifikan, median user Rp 750k).

## TIME_PATTERN
Pukul 02:14, di luar pola user (rata-rata 19-21).

## NETWORK_ANALYSIS
3 tetangga, 1 fraud rate > 0.8.

## ACTION_TAKEN
Hold transaksi; OTP dikirim.

## RECOMMENDATION
TOLAK transaksi ini. Indikasi penipuan kuat.
"""
    out = _parse_sar_sections(text)
    assert out["subject"].startswith("User 123")
    assert out["activity_overview"].startswith("Transaksi Rp 5jt")
    assert out["suspicion_reason"].startswith("Saliency")
    assert "Rp 5.000.000" in out["amount_involved"]
    assert "02:14" in out["time_pattern"]
    assert "tetangga" in out["network_analysis"]
    assert "Hold" in out["action_taken"]
    assert "TOLAK" in out["recommendation"]


def test_returns_all_eight_keys():
    """Public contract — dict must always have exactly 8 keys."""
    out = _parse_sar_sections("")
    assert set(out.keys()) == {
        "subject",
        "activity_overview",
        "suspicion_reason",
        "amount_involved",
        "time_pattern",
        "network_analysis",
        "action_taken",
        "recommendation",
    }


def test_handles_lowercase_headers():
    text = """## subject
S
## activity_overview
A
## suspicion_reason
R
## amount_involved
AM
## time_pattern
T
## network_analysis
N
## action_taken
ACT
## recommendation
REC
"""
    out = _parse_sar_sections(text)
    assert out["subject"] == "S"
    assert out["recommendation"] == "REC"


def test_handles_uppercase_headers():
    text = """## SUBJECT
Sub
## ACTIVITY_OVERVIEW
AO
## SUSPICION_REASON
SR
## AMOUNT_INVOLVED
AI
## TIME_PATTERN
TP
## NETWORK_ANALYSIS
NA
## ACTION_TAKEN
AT
## RECOMMENDATION
RC
"""
    out = _parse_sar_sections(text)
    assert out["subject"] == "Sub"
    assert out["recommendation"] == "RC"


def test_extra_markdown_levels_are_tolerated():
    text = """### SUBJECT
H3 OK.
#### ACTIVITY_OVERVIEW
H4 OK.
"""
    out = _parse_sar_sections(text)
    assert out["subject"] == "H3 OK."
    assert out["activity_overview"] == "H4 OK."


def test_missing_sections_fall_back_to_empty_string():
    text = """## SUBJECT
Hanya subject.

## RECOMMENDATION
TOLAK.
"""
    out = _parse_sar_sections(text)
    assert out["subject"] == "Hanya subject."
    assert out["activity_overview"] == ""
    assert out["suspicion_reason"] == ""
    assert out["amount_involved"] == ""
    assert out["time_pattern"] == ""
    assert out["network_analysis"] == ""
    assert out["action_taken"] == ""
    assert out["recommendation"] == "TOLAK."


def test_no_headers_falls_back_to_subject():
    """Legacy plain-text output goes entirely to `subject`."""
    text = "Ini paragraf panjang tanpa section header sama sekali."
    out = _parse_sar_sections(text)
    assert out["subject"] == text
    assert out["activity_overview"] == ""
    assert out["recommendation"] == ""


def test_empty_input_returns_all_empty_strings():
    out = _parse_sar_sections("")
    assert all(v == "" for v in out.values()), out


def test_collapses_excess_blank_lines():
    text = """## SUBJECT


Baris 1.



Baris 2.

## RECOMMENDATION

TOLAK.
"""
    out = _parse_sar_sections(text)
    assert "\n\n\n" not in out["subject"]
    assert "Baris 1" in out["subject"]
    assert "Baris 2" in out["subject"]
    assert out["recommendation"] == "TOLAK."


def test_section_order_preserved_regardless_of_input_order():
    """If LLM emits sections in scrambled order, parser still maps to right key."""
    text = """## RECOMMENDATION
TOLAK transaksi ini.

## SUBJECT
User berisiko.

## NETWORK_ANALYSIS
Korelasi ditemukan.
"""
    out = _parse_sar_sections(text)
    assert "TOLAK" in out["recommendation"]
    assert "berisiko" in out["subject"]
    assert "ditemukan" in out["network_analysis"]


def test_unrelated_section_headers_are_ignored():
    """Headers that aren't in the 8-section list are dropped, not kept."""
    text = """## SUBJECT
OK.

## BOGUS_SECTION
Should be ignored.

## RECOMMENDATION
TOLAK.
"""
    out = _parse_sar_sections(text)
    assert out["subject"] == "OK."
    assert out["recommendation"] == "TOLAK."
    # The bogus body must not leak into a recognized section.
    assert "Should be ignored" not in out["subject"]
    assert "Should be ignored" not in out["recommendation"]
    assert "BOGUS" not in out["subject"]
    assert "BOGUS" not in out["recommendation"]
