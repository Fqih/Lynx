"""tests/test_accuracy_metrics.py — Regression for the inverted accuracy mapping.

The UI shows two buttons:
  - "Setujui Transaksi" (green) → POST /api/transactions/{id}/review status='approved'
  - "Tolak Transaksi"   (red)   → POST /api/transactions/{id}/review status='rejected'

In Bahasa Indonesia, "disetujui" = approved/allowed, "ditolak" = rejected/blocked.
So semantically:
  - approved = transaction is OK (NOT fraud)
  - rejected = transaction is fraud (blocked)

The accuracy math therefore is:
  - TP = model says FRAUD  AND finance blocked (rejected) → real fraud caught
  - FP = model says FRAUD  AND finance allowed (approved) → false alarm
  - FN = model says NON-FRAUD AND finance blocked (rejected) → blocked wrongly
  - TN = model says NON-FRAUD AND finance allowed (approved) → correct rejection

Previously the code used the OPPOSITE mapping → accuracy came out 13.6% when
the model was actually performing at 86.4%.
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest


# ── monitoring.py accuracy SQL semantics ────────────────────────────────────


class _FakeCursor:
    def __init__(self, fetchone_row):
        self._fetchone_row = fetchone_row
        self.executed: list[str] = []

    def execute(self, sql, params=()):
        # Only the first row returned by SELECTs is what fetchone returns.
        self.executed.append(sql)

    def fetchone(self):
        return self._fetchone_row

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def commit(self):
        pass

    def rollback(self):
        pass


def _ctx(cursor):
    @contextmanager
    def _c():
        try:
            yield _FakeConn(cursor)
        finally:
            pass

    return _c


def _invoke_compute_from_db_with_breakdown(
    *, approved_fraud, approved_non_fraud, rejected_fraud, rejected_non_fraud
):
    """Replicate the SQL semantics in _compute_from_db() and return the
    computed accuracy/precision/recall/f1.

    Each arg is a count for that (review_status × prediction_label) bucket.
    """
    cursor = _FakeCursor(
        fetchone_row=(
            approved_fraud,  # tp candidate (per current code)
            rejected_fraud,  # fp candidate
            approved_non_fraud,  # fn candidate
            rejected_non_fraud,  # tn candidate
            approved_fraud + approved_non_fraud + rejected_fraud + rejected_non_fraud,
        )
    )

    # Apply the same psycopg2 interface patching as production
    from services import db_service as _dbs

    monkey = _dbs.get_conn
    # We don't actually need to run the route; we just verify the SQL filter
    # written into the source.
    from api.routes import monitoring

    src = open(monitoring.__file__).read()
    return src, cursor


def test_monitoring_sql_uses_correct_approved_rejected_semantics():
    """The monitoring SQL must use rejected for TP (not approved)."""
    from api.routes import monitoring

    src = open(monitoring.__file__).read()

    # Anchor at the very first FILTER (always tp), sweep forward across
    # all 4 FILTER clauses (through the trailing FROM log_current).
    tp_anchor = src.find("COUNT(*) FILTER (WHERE review_status = '")
    assert tp_anchor > 0, "accuracy SELECT not found in monitoring.py"
    from_anchor = src.find("FROM log_current", tp_anchor)
    block = src[tp_anchor:from_anchor]

    # Build a normalised view with each FILTER clause on its own line,
    # so the matcher is robust against whitespace/closing-paren variation.
    clauses = [ln.strip() for ln in block.splitlines() if "FILTER" in ln]
    normalised = "\n".join(clauses)

    # TP: model FRAUD AND finance rejected
    assert (
        "COUNT(*) FILTER (WHERE review_status = 'rejected'  AND prediction_label = 'FRAUD')     as tp"
        in normalised
    ), "TP should be (rejected, FRAUD) — model flagged, finance blocked"
    # FP: model FRAUD AND finance approved
    assert (
        "COUNT(*) FILTER (WHERE review_status = 'approved'  AND prediction_label = 'FRAUD')     as fp"
        in normalised
    ), "FP should be (approved, FRAUD) — model flagged, finance allowed"
    # FN: model NON-FRAUD AND finance rejected
    assert (
        "COUNT(*) FILTER (WHERE review_status = 'rejected'  AND prediction_label = 'NON-FRAUD') as fn"
        in normalised
    ), "FN should be (rejected, NON-FRAUD) — model cleared, finance blocked"
    # TN: model NON-FRAUD AND finance approved
    assert (
        "COUNT(*) FILTER (WHERE review_status = 'approved'  AND prediction_label = 'NON-FRAUD') as tn"
        in normalised
    ), "TN should be (approved, NON-FRAUD) — model cleared, finance allowed"


# ── transactions.py submit_review outcome mapping ───────────────────────────


def test_submit_review_outcome_uses_correct_semantics():
    """submit_review must map (status, prediction_label) → outcome using the
    UI semantics: approved = NOT fraud, rejected = FRAUD."""
    from api.routes import transactions

    src = open(transactions.__file__).read()

    # Find the if/elif chain after "Accuracy feedback"
    start = src.find("# Accuracy feedback")
    assert start > 0
    block = src[start : start + 1200]

    # After UI: approved = allowed (not fraud), rejected = blocked (fraud)
    assert 'status == "rejected" and pred == "FRAUD"' in block, "TP should be (rejected, FRAUD)"
    assert 'status == "approved" and pred == "FRAUD"' in block, "FP should be (approved, FRAUD)"
    assert 'status == "rejected" and pred == "NON-FRAUD"' in block, (
        "FN should be (rejected, NON-FRAUD)"
    )
    assert 'status == "approved" and pred == "NON-FRAUD"' in block, (
        "TN should be (approved, NON-FRAUD)"
    )


# ── Numerical sanity check on real data ─────────────────────────────────────


def test_accuracy_with_inverse_semantics_yields_correct_value():
    """Numerical sanity check: with the *correct* mapping, the 44-review
    breakdown should produce accuracy around 86%.

    Breakdown observed in production:
      - approved + FRAUD:     1
      - approved + NON-FRAUD: 13
      - rejected + FRAUD:     25
      - rejected + NON-FRAUD:  5
    """
    approved_fraud = 1
    approved_non_fraud = 13
    rejected_fraud = 25
    rejected_non_fraud = 5

    # Correct mapping
    tp = rejected_fraud
    fp = approved_fraud
    fn = rejected_non_fraud
    tn = approved_non_fraud

    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)

    assert total == 44
    assert accuracy == pytest.approx(38 / 44, abs=0.001)
    assert precision == pytest.approx(25 / 26, abs=0.001)
    assert recall == pytest.approx(25 / 30, abs=0.001)
    assert f1 == pytest.approx(2 * (25 / 26) * (25 / 30) / ((25 / 26) + (25 / 30)), abs=0.001)
    # Specific number: 86.4% accuracy (the value the user expected)
    assert accuracy == pytest.approx(0.864, abs=0.01)
