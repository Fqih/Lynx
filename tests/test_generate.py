"""tests/test_generate.py — Regression tests for /api/generate/sample.

Exercises:
- _row_to_form: pure function, no model load needed. Regression for the
  `name 'math' is not defined` bug that crashed the endpoint whenever the
  CTGAN model fell back to dummy data (or whenever any row was returned).
- /api/generate/sample: end-to-end with a stubbed CTGAN so we don't need
  the real model on disk.
"""

from __future__ import annotations

import pandas as pd
import pytest

from api.routes.generate import _row_to_form, _sample_for_label


# ── _row_to_form: pure function regression ────────────────────────────────────


def _fake_row(**overrides):
    """Build a pandas Series resembling a CTGAN sample row."""
    base = {
        "Amount_log": 4.5,  # → amount ≈ e^4.5 - 1 ≈ 89
        "Hour": 14,
        "MCC": 5411,
        "Zip": 10001,
        "Is_Online": 1,
        "Use_Chip": 0,
        "Is_Swipe": 0,
        "Has_Error": 0,
        "Is_Fraud": 1,
    }
    base.update(overrides)
    return pd.Series(base)


def test_row_to_form_uses_math_expm1():
    """Regression: previously crashed with NameError when math wasn't imported.
    The fix added `import math` to api/routes/generate.py.
    """
    row = _fake_row(Amount_log=4.5)
    out = _row_to_form(row, "fraud")

    # math.expm1(4.5) ≈ 88.99, rounded to 2dp
    assert isinstance(out["amount"], float)
    assert out["amount"] == pytest.approx(89.0, abs=0.05)
    assert out["hint_label"] == "fraud"
    assert out["is_fraud_ctgan"] == 1


def test_row_to_form_handles_low_amount_log():
    """Amount_log=0 → amount ≈ e^0 - 1 = 0; should clamp to ≥ 0.01."""
    row = _fake_row(Amount_log=0.0)
    out = _row_to_form(row, "non_fraud")
    assert out["amount"] >= 0.01


def test_row_to_form_clamps_hour():
    """Hour values outside 0-23 should be clamped (CTGAN doesn't know range)."""
    row = _fake_row(Hour=99)
    out = _row_to_form(row, "fraud")
    assert 0 <= out["hour"] <= 23


def test_row_to_form_defaults_user_id_and_merchant():
    """user_id and merchant_name should be populated (placeholder)."""
    row = _fake_row()
    out = _row_to_form(row, "fraud")
    assert isinstance(out["user_id"], int)
    assert 0 <= out["user_id"] <= 999
    assert out["merchant_name"].startswith("merchant_")


# ── /api/generate/sample: stubbed end-to-end ─────────────────────────────────


class _StubCTGAN:
    """Drop-in for the real joblib-loaded CTGAN.

    Returns 50 dummy rows directly (bypasses the file-path workaround).
    """

    def sample(self, num_rows=50, output_file_path=None):
        return pd.DataFrame(
            {
                "Amount_log": [4.5] * num_rows,
                "Hour": [14] * num_rows,
                "MCC": [5411] * num_rows,
                "Zip": [10001] * num_rows,
                "Is_Online": [1] * num_rows,
                "Use_Chip": [0] * num_rows,
                "Is_Swipe": [0] * num_rows,
                "Has_Error": [0] * num_rows,
                "Is_Fraud": [1 if i % 2 == 0 else 0 for i in range(num_rows)],
            }
        )


def test_sample_for_label_fraud(monkeypatch):
    """Stub CTGAN, request fraud → returns form dict without raising."""
    # Force the module to use our stub on the next call
    import api.routes.generate as gen_mod

    monkeypatch.setattr(gen_mod, "_ctgan_model", _StubCTGAN())

    out = _sample_for_label("fraud", max_attempts=5)
    assert out["hint_label"] == "fraud"
    assert out["amount"] >= 0.01


def test_sample_for_label_non_fraud(monkeypatch):
    """Stub CTGAN, request non_fraud → returns form dict without raising."""
    import api.routes.generate as gen_mod

    monkeypatch.setattr(gen_mod, "_ctgan_model", _StubCTGAN())

    out = _sample_for_label("non_fraud", max_attempts=5)
    assert out["hint_label"] == "non_fraud"


def test_sample_for_label_invalid_raises():
    """Invalid label should raise ValueError."""
    import api.routes.generate as gen_mod

    gen_mod._ctgan_model = _StubCTGAN()

    with pytest.raises(ValueError):
        _sample_for_label("bogus", max_attempts=1)
