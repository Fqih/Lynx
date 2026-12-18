"""Unit tests for _parse_synthesis_sections.

The parser splits synthesis LLM output into 4 structured fields:
  profil_user, profil_merchant, korelasi, rekomendasi

It is prompt-engineering-aware: the LLM emits headers like
`## PROFIL_USER`, `## PROFIL_MERCHANT`, etc. The parser must handle
missing sections (fallback), case-insensitive matches, and legacy
plain-text output (no headers).
"""

from services import llm_service


def test_parses_all_four_sections():
    text = """## PROFIL_USER
Pola transaksi user X menunjukkan aktivitas normal.

## PROFIL_MERCHANT
Merchant Y memiliki fraud rate rendah dan pola konsisten.

## KORELASI
Amount transaksi sesuai dengan kategori MCC merchant.

## REKOMENDASI
SETUJI transaksi ini. Transaksi terlihat normal dan tidak mencurigakan.
"""
    out = llm_service._parse_synthesis_sections(text)
    assert out["profil_user"].startswith("Pola transaksi")
    assert out["profil_merchant"].startswith("Merchant Y")
    assert out["korelasi"].startswith("Amount transaksi")
    assert "SETUJI" in out["rekomendasi"]


def test_handles_lowercase_headers():
    text = """## profil_user
Aktivitas user rendah risiko.

## profil_merchant
Merchant stabil.

## korelasi
Pola sesuai MCC.

## rekomendasi
SETUJI transaksi ini.
"""
    out = llm_service._parse_synthesis_sections(text)
    assert "rendah risiko" in out["profil_user"]
    assert "stabil" in out["profil_merchant"]
    assert "sesuai MCC" in out["korelasi"]
    assert "SETUJI" in out["rekomendasi"]


def test_missing_sections_fall_back_to_empty_string():
    text = """## PROFIL_USER
Hanya profil user yang tersedia.

## KORELASI
Hanya korelasi yang tersedia.
"""
    out = llm_service._parse_synthesis_sections(text)
    assert "Hanya profil user" in out["profil_user"]
    assert out["profil_merchant"] == ""
    assert "Hanya korelasi" in out["korelasi"]
    assert out["rekomendasi"] == ""


def test_no_headers_falls_back_to_profil_user():
    """Legacy plain-text output (no headers) goes entirely to profil_user."""
    text = "Ini paragraf panjang tanpa section header sama sekali."
    out = llm_service._parse_synthesis_sections(text)
    assert out["profil_user"] == text
    assert out["profil_merchant"] == ""
    assert out["korelasi"] == ""
    assert out["rekomendasi"] == ""


def test_empty_input_returns_all_empty_strings():
    out = llm_service._parse_synthesis_sections("")
    assert out == {
        "profil_user": "",
        "profil_merchant": "",
        "korelasi": "",
        "rekomendasi": "",
    }


def test_collapses_excess_blank_lines_in_sections():
    text = """## PROFIL_USER


Baris 1.



Baris 2.

## KORELASI

Baris korelasi.
"""
    out = llm_service._parse_synthesis_sections(text)
    # Triple+ newlines collapse to double
    assert "\n\n\n" not in out["profil_user"]
    assert "Baris 1" in out["profil_user"]
    assert "Baris 2" in out["profil_user"]
    assert "Baris korelasi" in out["korelasi"]


def test_extra_markdown_levels_are_tolerated():
    """Parser must accept ##, ###, #### alike — model occasionally varies."""
    text = """### PROFIL_USER
Header level 3 OK.

#### PROFIL_MERCHANT
Header level 4 OK.
"""
    out = llm_service._parse_synthesis_sections(text)
    assert "Header level 3" in out["profil_user"]
    assert "Header level 4" in out["profil_merchant"]


def test_section_order_preserved_regardless_of_input_order():
    """If LLM emits sections in unusual order, parser still maps to right key."""
    text = """## REKOMENDASI
TOLAK transaksi ini.

## PROFIL_USER
User berisiko tinggi.

## KORELASI
Korelasi ditemukan.
"""
    out = llm_service._parse_synthesis_sections(text)
    assert "TOLAK" in out["rekomendasi"]
    assert "berisiko tinggi" in out["profil_user"]
    assert "ditemukan" in out["korelasi"]
