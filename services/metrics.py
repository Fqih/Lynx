"""services/metrics.py — Shared Prometheus metrics definitions (single source).

Import these from here to avoid duplicate Counter/Histogram registrations
(which would raise `Duplicated timeseries in CollectorRegistry`).
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram

INFERENCE_TIMER = Histogram(
    "model_inference_duration_seconds",
    "GAT inference duration in seconds",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)

LLM_TIMER = Histogram(
    "llm_explanation_duration_seconds",
    "DeepSeek explanation duration in seconds (incl. tool-calling loop)",
    buckets=[0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
)

LLM_TOOL_CALL_COUNTER = Counter(
    "llm_tool_calls_total",
    "Total tool calls made by DeepSeek agent loops",
    ["tool_name", "agent_role"],
)

LLM_AGENT_ITERATION_COUNTER = Counter(
    "llm_agent_iterations_total",
    "Total ReAct iterations executed by DeepSeek analyst agents",
    ["agent_role", "outcome"],  # outcome: "final" | "exhausted_iter" | "exhausted_tools"
)

LLM_TOKEN_COUNTER = Counter(
    "llm_tokens_total",
    "Total LLM tokens consumed (prompt + completion)",
    ["model", "kind"],  # kind: "prompt" | "completion" | "total"
)

LLM_REQUEST_COUNTER = Counter(
    "llm_requests_total",
    "Total LLM API requests",
    ["model", "status"],  # status: "success" | "error"
)

LLM_COST_USD = Counter(
    "llm_cost_usd_total",
    "Estimated LLM cost in USD (sum of per-token pricing × token count)",
    ["model"],
)

FRAUD_PRED_COUNTER = Counter(
    "fraud_predictions_total",
    "Total fraud predictions",
    ["prediction_label", "risk_level"],
)

TX_SUBMITTED_COUNTER = Counter(
    "transactions_submitted_total",
    "Total transactions submitted from demo",
)

REVIEW_COUNTER = Counter(
    "review_actions_total",
    "Total review actions",
    ["status"],
)

ACCURACY_COUNTER = Counter(
    "model_accuracy_feedback_total",
    "Model accuracy feedback",
    ["outcome"],
)


__all__ = [
    "INFERENCE_TIMER",
    "LLM_TIMER",
    "LLM_TOOL_CALL_COUNTER",
    "LLM_AGENT_ITERATION_COUNTER",
    "LLM_TOKEN_COUNTER",
    "LLM_REQUEST_COUNTER",
    "LLM_COST_USD",
    "FRAUD_PRED_COUNTER",
    "TX_SUBMITTED_COUNTER",
    "REVIEW_COUNTER",
    "ACCURACY_COUNTER",
]
