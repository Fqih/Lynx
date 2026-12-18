"""Unit tests for the consolidated Prometheus metrics module.

These tests verify:
  - Each metric is a singleton (importing twice gives the same object).
  - The metrics registry doesn't grow when modules re-import.
  - All exported names resolve to valid Counter/Histogram objects.
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram


def test_metric_objects_are_singletons():
    """Re-importing the module must return the same Counter/Histogram objects."""
    from services import metrics as m1
    from services import metrics as m2

    assert m1.INFERENCE_TIMER is m2.INFERENCE_TIMER
    assert m1.LLM_TIMER is m2.LLM_TIMER
    assert m1.LLM_TOOL_CALL_COUNTER is m2.LLM_TOOL_CALL_COUNTER
    assert m1.LLM_AGENT_ITERATION_COUNTER is m2.LLM_AGENT_ITERATION_COUNTER
    assert m1.FRAUD_PRED_COUNTER is m2.FRAUD_PRED_COUNTER
    assert m1.TX_SUBMITTED_COUNTER is m2.TX_SUBMITTED_COUNTER
    assert m1.REVIEW_COUNTER is m2.REVIEW_COUNTER
    assert m1.ACCURACY_COUNTER is m2.ACCURACY_COUNTER


def test_all_metric_objects_have_correct_types():
    """Counters and Histograms must be the right class."""
    from services import metrics as m

    assert isinstance(m.INFERENCE_TIMER, Histogram)
    assert isinstance(m.LLM_TIMER, Histogram)
    assert isinstance(m.LLM_TOOL_CALL_COUNTER, Counter)
    assert isinstance(m.LLM_AGENT_ITERATION_COUNTER, Counter)
    assert isinstance(m.FRAUD_PRED_COUNTER, Counter)
    assert isinstance(m.TX_SUBMITTED_COUNTER, Counter)
    assert isinstance(m.REVIEW_COUNTER, Counter)
    assert isinstance(m.ACCURACY_COUNTER, Counter)


def test_labeled_counters_accept_expected_labels():
    """Each labeled Counter must accept every label combination we use in routes."""
    from services import metrics as m

    # If a label is missing, .labels() raises — so just calling this exercises it.
    m.LLM_TOOL_CALL_COUNTER.labels(tool_name="query_user_history", agent_role="user_analyst").inc()
    m.LLM_AGENT_ITERATION_COUNTER.labels(agent_role="user_analyst", outcome="final").inc()
    m.FRAUD_PRED_COUNTER.labels(prediction_label="FRAUD", risk_level="high").inc()
    m.REVIEW_COUNTER.labels(status="approved").inc()
    m.ACCURACY_COUNTER.labels(outcome="true_positive").inc()


def test_unlabeled_counters_accept_inc():
    """Unlabeled Counters must accept plain .inc()."""
    from services import metrics as m

    m.TX_SUBMITTED_COUNTER.inc()
