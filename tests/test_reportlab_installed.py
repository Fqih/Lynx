"""Test reportlab is installed (required for SAR PDF export).

If this test fails, run `uv add reportlab` (or `pip install reportlab`).
"""

import importlib


def test_reportlab_imports():
    """reportlab must be importable from the active environment."""
    mod = importlib.import_module("reportlab")
    assert mod is not None
    assert hasattr(mod, "Version"), "reportlab.Version missing — broken install"
