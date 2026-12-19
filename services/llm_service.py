"""services/llm_service.py — Agentic XAI pipeline with DeepSeek function calling & ReAct loop.

Architecture:
    - 3 agents: USER analyst, MERCHANT analyst, SENIOR synthesizer
    - Each analyst runs an agent loop (ReAct-style) that can call tools to fetch
      extra data before producing the final answer.
    - Tools wrap existing services (db_service, memgraph_service) so the LLM
      can pull real data on demand instead of relying on pre-injected context.
    - Synthesis stage glues the two analyses together with a stronger model.

Notes:
    - DeepSeek's OpenAI-compatible API supports `tools` and `tool_choice`.
      The official function-calling models are `deepseek-chat` (V3) and
      `deepseek-reasoner` (R1). We use `deepseek-chat` for the analyst
      agents (cheap/fast) and `deepseek-reasoner` for the synthesis step.
    - Each agent loop is bounded by `MAX_AGENT_ITERATIONS` to prevent runaway
      cost if the model gets stuck calling tools.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable

import httpx
from dotenv import load_dotenv
from openai import OpenAI

from services import db_service
from services.metrics import (
    LLM_TOOL_CALL_COUNTER,
    LLM_AGENT_ITERATION_COUNTER,
    LLM_TOKEN_COUNTER,
    LLM_REQUEST_COUNTER,
    LLM_COST_USD,
)

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

# Any OpenAI-compatible endpoint works (DeepSeek by default). DEEPSEEK_* names
# are still honoured so existing deployments keep working.
LLM_MODE = os.getenv("LLM_MODE", "live").lower()  # "live" or "mock" (offline, no key needed)
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_API_KEY = LLM_API_KEY  # backward-compatible alias
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")

# Cheap/fast model for analyst agents (supports function calling)
AGENT_MODEL = os.getenv("LLM_AGENT_MODEL") or os.getenv("DEEPSEEK_AGENT_MODEL", "deepseek-chat")
# Reasoning model for the final synthesis step
SYNTH_MODEL = os.getenv("LLM_SYNTH_MODEL") or os.getenv("DEEPSEEK_SYNTH_MODEL", "deepseek-reasoner")

LLM_TIMEOUT_SECONDS = 30  # wall-clock cap per agent loop
MAX_AGENT_ITERATIONS = 5  # ReAct step cap
MAX_TOOL_CALLS_PER_LOOP = 8  # hard cap on tool invocations
AGENT_TEMPERATURE = 0  # deterministic for fraud detection
AGENT_MAX_TOKENS = 1500

# DeepSeek pricing (USD per 1M tokens). Override via env for custom contracts.
# Defaults: V3 = $0.14 in / $0.28 out, R1 = $0.55 in / $2.19 out (ref: deepseek.com).
_PRICING: dict[str, tuple[float, float]] = {
    # model: (input_usd_per_million, output_usd_per_million)
    "deepseek-chat": (0.14, 0.28),
    "deepseek-reasoner": (0.55, 2.19),
}


def _model_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a single completion."""
    in_rate, out_rate = _PRICING.get(model, (0.0, 0.0))
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000


SYSTEM_PROMPT_USER_ANALYST = """
Anda adalah USER BEHAVIOR ANALYST untuk fraud detection.

ATURAN:
- Anda punya akses ke beberapa tools (fungsi) untuk mengambil data tambahan tentang user.
- Gunakan tools HANYA jika informasi yang tersedia belum cukup untuk menjawab.
- Setelah Anda yakin punya cukup data, langsung berikan analisis final.
- Format output: 2 paragraf + 1 kalimat rekomendasi. Bahasa Indonesia formal.
- Maksimal 300 kata, TANPA markdown/bold/bintang.
- Saliency Map = MAGNITUDE kontribusi fitur, BUKAN arah positif/negatif.
- Jangan sebutkan Anda menggunakan tools.

PARAGRAF 1 (Analisis Fitur): 2-3 fitur saliency + konteks.
PARAGRAF 2 (Analisis Jaringan): graph trace + attention weights, pola mencurigakan?

REKOMENDASI (WAJIB):
- fraud_rate >= 0.5 -> "TOLAK transaksi ini. Transaksi memiliki indikasi penipuan yang kuat."
- fraud_rate <  0.5 -> "SETUJI transaksi ini. Transaksi terlihat normal dan tidak mencurigakan."
"""

SYSTEM_PROMPT_MERCHANT_ANALYST = """
Anda adalah MERCHANT BEHAVIOR ANALYST untuk fraud detection.

ATURAN:
- Anda punya akses ke beberapa tools (fungsi) untuk mengambil data tambahan tentang merchant.
- Gunakan tools HANYA jika informasi yang tersedia belum cukup untuk menjawab.
- Setelah Anda yakin punya cukup data, langsung berikan analisis final.
- Format output: 2 paragraf + 1 kalimat rekomendasi. Bahasa Indonesia formal.
- Maksimal 300 kata, TANPA markdown/bold/bintang.
- Jangan sebutkan Anda menggunakan tools.

PARAGRAF 1 (Profil Merchant): fraud rate, konsistensi pola transaksi, sinyal collusion.
PARAGRAF 2 (Konsistensi MCC): apakah amount sesuai kategori merchant? jam transaksi wajar?

REKOMENDASI (WAJIB):
- fraud_rate >= 0.5 -> "TOLAK transaksi ini. Transaksi memiliki indikasi penipuan yang kuat."
- fraud_rate <  0.5 -> "SETUJI transaksi ini. Transaksi terlihat normal dan tidak mencurigakan."
"""

SYSTEM_PROMPT_SYNTHESIS = """
Anda analis senior fraud detection. Gabungkan hasil analisis USER analyst + MERCHANT analyst.

FORMAT WAJIB — gunakan 4 section header persis seperti di bawah ini, tiap section
diikuti satu paragraf ringkas (3-5 kalimat). Maksimal 400 kata total. Bahasa Indonesia
formal, TANPA markdown bold/bintang/list.

## PROFIL_USER
Pola transaksi, fitur saliency yang berpengaruh, fraud rate user, sinyal mencurigakan.

## PROFIL_MERCHANT
Fraud rate merchant, konsistensi pola transaksi, indikasi collusion/pencucian.

## KORELASI
Pola terorganisir antara user dan merchant? amount sesuai MCC? waktu konsisten dengan
pola user biasa? network tetangga mendukung atau membantah hipotesis fraud?

## REKOMENDASI
Tepat satu kalimat mengikuti ATURAN REKOMENDASI di bawah. TIDAK BOLEH ada kalimat lain.

ATURAN REKOMENDASI (WAJIB, pilih salah satu):
- prediction_label=FRAUD & confidence_score >= 0.70 -> "TOLAK transaksi ini. Transaksi memiliki indikasi penipuan yang kuat."
- prediction_label=FRAUD & 0.40 <= confidence_score < 0.70 -> "SEBAIKNYA DITOLAK. Confidence cukup tinggi, namun tidak meyakinkan untuk langsung menolak. Review manual diperlukan."
- prediction_label=FRAUD & confidence_score < 0.40 -> "SETUJI dengan catatan. Confidence rendah, indicate transaksi normal."
- prediction_label=NON-FRAUD -> "SETUJI transaksi ini. Transaksi terlihat normal dan tidak mencurigakan."
"""


# ── Tool registry ─────────────────────────────────────────────────────────────
# Each tool = (OpenAI tool spec, callable). Callable receives kwargs from LLM.


def _tool_query_user_history(user_id: int, limit: int = 20) -> dict:
    """Fetch recent transaction history for a user."""
    try:
        rows = db_service.get_user_history(int(user_id))
        return {"user_id": int(user_id), "history": rows[: int(limit)]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"failed to fetch user history: {e}"}


def _tool_get_merchant_fraud_rate(merchant_name: str) -> dict:
    """Return fraud rate (0..1) for a merchant based on transaction history."""
    try:
        rate = db_service.get_merchant_fraud_rate(str(merchant_name))
        return {"merchant_name": str(merchant_name), "fraud_rate": float(rate)}
    except Exception as e:  # noqa: BLE001
        return {"error": f"failed to fetch merchant fraud rate: {e}"}


def _tool_get_user_fraud_rate(user_id: int) -> dict:
    """Return fraud rate (0..1) for a user based on transaction history.

    Combines `transactions` (historical) and `log_current` (demo) so demo-only
    users get a non-zero rate once they submit fraudulent demos.
    """
    try:
        rate, source = db_service.get_user_fraud_rate(int(user_id))
        return {
            "user_id": int(user_id),
            "fraud_rate": float(rate),
            "source": source,  # 'transactions' | 'log_current' | 'empty'
        }
    except Exception as e:  # noqa: BLE001
        return {"error": f"failed to fetch user fraud rate: {e}"}


def _tool_get_merchant_tx_history(merchant_name: str, limit: int = 20) -> dict:
    """Fetch recent transactions for a merchant."""
    try:
        rows = db_service.get_merchant_tx_history(str(merchant_name), int(limit))
        return {"merchant_name": str(merchant_name), "transactions": rows}
    except Exception as e:  # noqa: BLE001
        return {"error": f"failed to fetch merchant tx history: {e}"}


def _tool_get_bfs_neighbors(user_id: int, depth: int = 2) -> dict:
    """BFS-style neighbor listing.

    Backed by Postgres (log_current) rather than Memgraph — keeps the agent
    stable when the graph container is empty / freshly-restored. Output
    format mirrors memgraph_service.get_bfs_neighbors() so prompts are
    interchangeable.
    """
    try:
        return {
            "user_id": int(user_id),
            "depth": int(depth),
            "neighbors": db_service.get_user_neighbors_from_db(int(user_id), int(depth)),
        }
    except Exception as e:  # noqa: BLE001
        return {"error": f"failed to fetch BFS neighbors: {e}"}


def _tool_get_degree_centrality(user_id: int, merchant_name: str) -> dict:
    """Degree centrality for a user/merchant pair from Postgres log_current."""
    try:
        return {
            "user_id": int(user_id),
            "merchant_name": str(merchant_name),
            "centrality": db_service.get_degree_centrality_from_db(
                int(user_id), str(merchant_name)
            ),
        }
    except Exception as e:  # noqa: BLE001
        return {"error": f"failed to fetch degree centrality: {e}"}


TOOL_REGISTRY: dict[str, Callable[..., dict]] = {
    "query_user_history": _tool_query_user_history,
    "get_merchant_fraud_rate": _tool_get_merchant_fraud_rate,
    "get_user_fraud_rate": _tool_get_user_fraud_rate,
    "get_merchant_tx_history": _tool_get_merchant_tx_history,
    "get_bfs_neighbors": _tool_get_bfs_neighbors,
    "get_degree_centrality": _tool_get_degree_centrality,
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_user_history",
            "description": "Ambil riwayat transaksi terakhir seorang user. Gunakan jika ingin melihat pola transaksi user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "integer", "description": "User ID"},
                    "limit": {
                        "type": "integer",
                        "description": "Jumlah transaksi yang diambil (default 20)",
                    },
                },
                "required": ["user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_user_fraud_rate",
            "description": "Ambil fraud rate (0..1) seorang user berdasarkan history transaksinya.",
            "parameters": {
                "type": "object",
                "properties": {"user_id": {"type": "integer", "description": "User ID"}},
                "required": ["user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_merchant_fraud_rate",
            "description": "Ambil fraud rate (0..1) sebuah merchant berdasarkan history transaksinya.",
            "parameters": {
                "type": "object",
                "properties": {"merchant_name": {"type": "string", "description": "Nama merchant"}},
                "required": ["merchant_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_merchant_tx_history",
            "description": "Ambil transaksi terakhir sebuah merchant. Berguna untuk cek pola transaksi merchant.",
            "parameters": {
                "type": "object",
                "properties": {
                    "merchant_name": {"type": "string", "description": "Nama merchant"},
                    "limit": {"type": "integer", "description": "Jumlah transaksi (default 20)"},
                },
                "required": ["merchant_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_bfs_neighbors",
            "description": "Cari tetangga user di graph transaksi sampai N-hop. Berguna untuk melihat konektivitas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "integer", "description": "User ID"},
                    "depth": {
                        "type": "integer",
                        "description": "Jumlah hop (1-3)",
                        "minimum": 1,
                        "maximum": 3,
                    },
                },
                "required": ["user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_degree_centrality",
            "description": "Hitung degree centrality user dan merchant di graph transaksi.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "integer", "description": "User ID"},
                    "merchant_name": {"type": "string", "description": "Nama merchant"},
                },
                "required": ["user_id", "merchant_name"],
            },
        },
    },
]


# ── HTTP client & LLM helpers ─────────────────────────────────────────────────

_http_client = httpx.Client(trust_env=False, timeout=60.0)


def _get_client() -> OpenAI:
    if not LLM_API_KEY:
        raise EnvironmentError(
            "LLM_API_KEY (or DEEPSEEK_API_KEY) is not set; use LLM_MODE=mock to run offline"
        )
    return OpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        http_client=_http_client,
    )


_MOCK_SECTIONS = (
    "SUBJECT",
    "ACTIVITY_OVERVIEW",
    "SUSPICION_REASON",
    "AMOUNT_INVOLVED",
    "TIME_PATTERN",
    "NETWORK_ANALYSIS",
    "ACTION_TAKEN",
    "RECOMMENDATION",
)


def _mock_response(caller: str) -> Any:
    """Deterministic stand-in for an LLM reply (LLM_MODE=mock). No network."""
    if "sar" in caller.lower():
        text = "\n\n".join(f"## {name}\n[mock] Placeholder text." for name in _MOCK_SECTIONS)
    else:
        text = (
            "[mock] Penjelasan contoh: LLM_MODE=mock aktif, sehingga tidak ada panggilan "
            "ke penyedia LLM. Atur LLM_MODE=live dan LLM_API_KEY untuk penjelasan nyata."
        )
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def _call_chat(
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    *,
    caller: str = "unknown",
    log_current_id: int | None = None,
) -> Any:
    """Wrapper around client.chat.completions.create with consistent params.

    Captures per-request usage metrics (tokens, cost, request count) using
    the response.usage payload returned by the OpenAI-compatible SDK, AND
    persists each call to ai_request_logs (Task #47) so the DB fallback
    path on /monitoring can return real numbers when Prometheus is down.

    Errors are counted in Prometheus AND persisted as status='error'.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": AGENT_TEMPERATURE,
        "max_tokens": AGENT_MAX_TOKENS,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    if LLM_MODE == "mock":
        return _mock_response(caller)

    started = time.perf_counter()
    prompt = completion = 0
    cost = 0.0
    status = "error"
    error_message: str | None = None
    response = None

    try:
        response = _get_client().chat.completions.create(**kwargs)
    except Exception as e:
        error_message = str(e)[:500]
        LLM_REQUEST_COUNTER.labels(model=model, status="error").inc()
        _record_llm_call(
            model=model,
            caller=caller,
            log_current_id=log_current_id,
            started=started,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            status="error",
            error_message=error_message,
        )
        raise

    # ── Record usage (best-effort, OpenAI-compatible SDK returns .usage) ──
    usage = getattr(response, "usage", None)
    if usage is not None:
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        LLM_TOKEN_COUNTER.labels(model=model, kind="prompt").inc(prompt)
        LLM_TOKEN_COUNTER.labels(model=model, kind="completion").inc(completion)
        LLM_TOKEN_COUNTER.labels(model=model, kind="total").inc(prompt + completion)
        cost = _model_cost_usd(model, prompt, completion)
        LLM_COST_USD.labels(model=model).inc(cost)
    LLM_REQUEST_COUNTER.labels(model=model, status="success").inc()

    _record_llm_call(
        model=model,
        caller=caller,
        log_current_id=log_current_id,
        started=started,
        prompt_tokens=prompt,
        completion_tokens=completion,
        cost_usd=cost,
        status="success",
        error_message=None,
    )
    return response


def _record_llm_call(
    *,
    model: str,
    caller: str,
    log_current_id: int | None,
    started: float,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    status: str,
    error_message: str | None,
) -> None:
    """Best-effort persistence — never raises into the LLM call path.

    Postgres outage must not break an LLM response. We log a single warning
    line and swallow the exception. Returns None.
    """
    duration_ms = int((time.perf_counter() - started) * 1000)
    try:
        db_service.insert_llm_request_log(
            model=model,
            caller=caller,
            status=status,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            duration_ms=duration_ms,
            log_current_id=log_current_id,
            error_message=error_message,
        )
    except Exception as e:
        # Postgres may be down — keep the LLM call alive.
        print(f"[Warning] ai_request_logs insert failed: {e}")


# ── Agent loop (ReAct) ────────────────────────────────────────────────────────


def _run_agent_loop(
    system_prompt: str,
    user_prompt: str,
    tools: list[dict] | None = None,
    max_iterations: int = MAX_AGENT_ITERATIONS,
    max_tool_calls: int = MAX_TOOL_CALLS_PER_LOOP,
    agent_role: str = "unknown",
    log_current_id: int | None = None,
) -> tuple[str, list[dict]]:
    """ReAct-style agent loop with tool calling.

    Returns:
        (final_text, trace) where trace is a list of dicts:
          [{"iteration": int, "type": "tool_call" | "final" | "exhausted",
            "tool_name": str, "tool_args": dict, "tool_result": dict, ...}]

    The model decides whether to call a tool or produce a final answer.
    We iterate until:
      - The model returns a non-tool-call message (final answer), OR
      - max_iterations / max_tool_calls is reached (safety cutoff).
    """
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    tool_call_count = 0
    trace: list[dict] = []

    for iteration in range(max_iterations):
        response = _call_chat(
            AGENT_MODEL,
            messages,
            tools=tools,
            caller="analyst",
            log_current_id=log_current_id,
        )
        msg = response.choices[0].message

        # ── Case 1: model emits tool calls ──────────────────────────────────
        if getattr(msg, "tool_calls", None):
            # Append the assistant message that contains the tool_calls
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )

            for tc in msg.tool_calls:
                tool_call_count += 1
                if tool_call_count > max_tool_calls:
                    LLM_AGENT_ITERATION_COUNTER.labels(
                        agent_role=agent_role,
                        outcome="exhausted_tools",
                    ).inc()
                    trace.append(
                        {
                            "iteration": iteration,
                            "type": "exhausted",
                            "reason": "tool_call_budget_exceeded",
                        }
                    )
                    return "[LLM unavailable - exceeded tool call budget]", trace

                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    fn_args = {}

                fn = TOOL_REGISTRY.get(fn_name)
                if fn is None:
                    result: dict[str, Any] = {"error": f"unknown tool: {fn_name}"}
                else:
                    try:
                        result = fn(**fn_args)
                        LLM_TOOL_CALL_COUNTER.labels(
                            tool_name=fn_name,
                            agent_role=agent_role,
                        ).inc()
                    except Exception as e:  # noqa: BLE001
                        result = {"error": f"tool {fn_name} raised: {e}"}

                # Record the tool call in the trace so reviewers can audit
                # what data the agent pulled before making its decision.
                trace.append(
                    {
                        "iteration": iteration,
                        "type": "tool_call",
                        "tool_name": fn_name,
                        "tool_args": fn_args,
                        "tool_result": result,
                    }
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "content": json.dumps(result, default=str),
                    }
                )

            # Loop back so the model can observe tool outputs and continue.
            continue

        # ── Case 2: final answer (no tool calls) ────────────────────────────
        LLM_AGENT_ITERATION_COUNTER.labels(
            agent_role=agent_role,
            outcome="final",
        ).inc()
        return (msg.content or "").strip(), trace

    LLM_AGENT_ITERATION_COUNTER.labels(
        agent_role=agent_role,
        outcome="exhausted_iter",
    ).inc()
    trace.append({"iteration": max_iterations, "type": "exhausted", "reason": "iteration_limit"})
    return "[LLM unavailable - agent loop exhausted]", trace


# ── Public entrypoints ────────────────────────────────────────────────────────


def _analyze_user_trace_agentic(
    user_id: int,
    saliency: dict,
    attention: dict,
    memgraph_trace: str,
    bfs_neighbors: str,
    pagerank_scores: str,
    user_fraud_rate: float = 0.0,
    log_current_id: int | None = None,
) -> tuple[str, list[dict]]:
    """USER analyst agent — runs ReAct loop with access to user-related tools.

    Returns: (final_text, trace)
    """
    top_saliency = dict(sorted(saliency.items(), key=lambda x: x[1], reverse=True)[:5])
    top_attention = dict(sorted(attention.items(), key=lambda x: x[1], reverse=True)[:5])

    user_prompt = (
        f"Analisis FOCUS pada USER behavior.\n\n"
        f"User ID: {user_id}\n"
        f"Fraud Rate: {user_fraud_rate:.4f} ({user_fraud_rate * 100:.1f}%)\n\n"
        f"Saliency Map (magnitude kontribusi fitur):\n{json.dumps(top_saliency, indent=2)}\n\n"
        f"Attention Weights (top neighbor influence):\n{json.dumps(top_attention, indent=2)}\n\n"
        f"Graph Analysis (initial snapshot):\n"
        f"  Memgraph Trace: {memgraph_trace}\n"
        f"  BFS Neighbor: {bfs_neighbors}\n"
        f"  PageRank (degree centrality): {pagerank_scores}\n\n"
        f"Jika informasi di atas belum cukup untuk menilai pola user, gunakan tools "
        f"(query_user_history, get_user_fraud_rate, get_bfs_neighbors) untuk mengambil "
        f"data tambahan. Setelah cukup, langsung berikan analisis final 2 paragraf + 1 "
        f"rekomendasi. Bahasa Indonesia formal."
    )

    try:
        result, trace = _run_agent_loop(
            SYSTEM_PROMPT_USER_ANALYST,
            user_prompt,
            tools=TOOL_SPECS,
            agent_role="user_analyst",
            log_current_id=log_current_id,
        )
        print(
            f"[DeepSeek-Chat] USER analyst selesai: {len(result)} chars, {len(trace)} trace events"
        )
        return result, trace
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"🔴 [DeepSeek Error] USER analyst gagal: {e}")
        return "[LLM unavailable - user analysis]", []


def _analyze_merchant_trace_agentic(
    merchant_name: str,
    merchant_fraud_rate: float,
    mcc: str,
    tx_history: list[dict],
    log_current_id: int | None = None,
) -> tuple[str, list[dict]]:
    """MERCHANT analyst agent — runs ReAct loop with access to merchant tools.

    Returns: (final_text, trace)
    """
    if tx_history:
        rows = [
            f"- user={tx.get('user_id')}, amount={tx.get('amount'):.2f}, "
            f"hour={tx.get('hour')}, online={tx.get('is_online')}, fraud={tx.get('is_fraud')}"
            for tx in tx_history[:20]
        ]
        history_str = "\n".join(rows)
    else:
        history_str = "(tidak ada history transaksi di pre-fetch)"

    merchant_prompt = (
        f"Analisis FOCUS pada MERCHANT behavior.\n\n"
        f"Merchant: {merchant_name}\n"
        f"Fraud Rate: {merchant_fraud_rate:.4f} ({merchant_fraud_rate * 100:.1f}%)\n"
        f"MCC: {mcc}\n\n"
        f"Transaction History (sample pre-fetched):\n{history_str}\n\n"
        f"Jika informasi di atas belum cukup, gunakan tools (get_merchant_fraud_rate, "
        f"get_merchant_tx_history, get_degree_centrality) untuk menarik data tambahan. "
        f"Setelah cukup, berikan analisis final 2 paragraf + 1 rekomendasi. Bahasa Indonesia formal."
    )

    try:
        result, trace = _run_agent_loop(
            SYSTEM_PROMPT_MERCHANT_ANALYST,
            merchant_prompt,
            tools=TOOL_SPECS,
            agent_role="merchant_analyst",
            log_current_id=log_current_id,
        )
        print(
            f"[DeepSeek-Chat] MERCHANT analyst selesai: {len(result)} chars, "
            f"{len(trace)} trace events"
        )
        return result, trace
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"🔴 [DeepSeek Error] MERCHANT analyst gagal: {e}")
        return "[LLM unavailable - merchant analysis]", []


# ── Synthesis parser ───────────────────────────────────────────────────────────

import re as _re

_SYNTHESIS_SECTIONS = ("PROFIL_USER", "PROFIL_MERCHANT", "KORELASI", "REKOMENDASI")
_SECTION_HEADER_RE = _re.compile(
    r"^\s*#{1,6}\s*(PROFIL_USER|PROFIL_MERCHANT|KORELASI|REKOMENDASI)\s*:?\s*$",
    _re.IGNORECASE | _re.MULTILINE,
)


def _parse_synthesis_sections(text: str) -> dict[str, str]:
    """Split synthesis output into 4 structured fields.

    Returns dict with keys: profil_user, profil_merchant, korelasi, rekomendasi.
    Each value is the trimmed text under that header. Missing sections fall
    back to empty string so the consumer can still display something useful.
    Falls back to the original text in `profil_user` if no headers are found.
    """
    if not text:
        return {
            k: ""
            for k in (
                "profil_user",
                "profil_merchant",
                "korelasi",
                "rekomendasi",
            )
        }

    matches = list(_SECTION_HEADER_RE.finditer(text))
    if not matches:
        # Legacy output — no headers. Treat whole thing as profile_user so
        # the consumer still has something to render.
        return {
            "profil_user": text.strip(),
            "profil_merchant": "",
            "korelasi": "",
            "rekomendasi": "",
        }

    sections: dict[str, str] = {
        k: ""
        for k in (
            "profil_user",
            "profil_merchant",
            "korelasi",
            "rekomendasi",
        )
    }
    key_map = {
        "PROFIL_USER": "profil_user",
        "PROFIL_MERCHANT": "profil_merchant",
        "KORELASI": "korelasi",
        "REKOMENDASI": "rekomendasi",
    }

    for i, m in enumerate(matches):
        section_key = key_map[m.group(1).upper()]
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        # Collapse multiple blank lines but keep single newlines for readability.
        body = _re.sub(r"\n{3,}", "\n\n", body)
        sections[section_key] = body

    return sections


def generate_explanation(
    user_id: int,
    merchant_name: str,
    classification: str,
    saliency: dict,
    attention: dict,
    memgraph_trace: str,
    bfs_neighbors: str,
    pagerank_scores: str,
    merchant_fraud_rate: float = 0.0,
    merchant_mcc: str = "",
    merchant_tx_history: list[dict] | None = None,
    user_fraud_rate: float = 0.0,
    confidence_score: float = 0.0,
    log_current_id: int | None = None,
) -> dict:
    """Pipeline Agentic XAI dengan function calling.

    Returns: dict dengan keys:
      - text:        final synthesized explanation (string)
      - user_analysis / merchant_analysis: intermediate agent outputs (string)
      - agent_trace: list of all tool calls + decisions (for audit)

    Tahapan:
      1. USER analyst + MERCHANT analyst berjalan paralel, masing-masing adalah
         ReAct loop yang boleh memanggil tools kapan saja.
      2. Synthesis agent (reasoner) menggabungkan kedua hasil menjadi laporan final.
    """
    if merchant_tx_history is None:
        merchant_tx_history = []

    user_trace: list[dict] = []
    merchant_trace: list[dict] = []

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_user = executor.submit(
            _analyze_user_trace_agentic,
            user_id,
            saliency,
            attention,
            memgraph_trace,
            bfs_neighbors,
            pagerank_scores,
            user_fraud_rate,
            log_current_id,
        )
        future_merchant = executor.submit(
            _analyze_merchant_trace_agentic,
            merchant_name,
            merchant_fraud_rate,
            merchant_mcc,
            merchant_tx_history,
            log_current_id,
        )

        try:
            user_analysis, user_trace = future_user.result(timeout=LLM_TIMEOUT_SECONDS)
        except FuturesTimeoutError:
            print(f"🔴 [DeepSeek Timeout] USER analyst exceeded {LLM_TIMEOUT_SECONDS}s")
            user_analysis = "[LLM timeout - user analysis unavailable]"

        try:
            merchant_analysis, merchant_trace = future_merchant.result(timeout=LLM_TIMEOUT_SECONDS)
        except FuturesTimeoutError:
            print(f"🔴 [DeepSeek Timeout] MERCHANT analyst exceeded {LLM_TIMEOUT_SECONDS}s")
            merchant_analysis = "[LLM timeout - merchant analysis unavailable]"

    synthesis_prompt = (
        f"Laporan Final - User & Merchant Analysis\n"
        f"User ID: {user_id} (Fraud Rate: {user_fraud_rate * 100:.1f}%)\n"
        f"Merchant: {merchant_name} (Fraud Rate: {merchant_fraud_rate * 100:.1f}%)\n"
        f"Prediction: {classification} | Confidence: {confidence_score * 100:.1f}%\n\n"
        f"--- ANALISIS USER (oleh agent yang boleh panggil tools) ---\n{user_analysis}\n\n"
        f"--- ANALISIS MERCHANT (oleh agent yang boleh panggil tools) ---\n{merchant_analysis}\n\n"
        f"Gabungkan jadi Laporan Final: 3 paragraf + 1 rekomendasi."
    )

    try:
        result = (
            _call_chat(
                SYNTH_MODEL,
                [
                    {"role": "system", "content": SYSTEM_PROMPT_SYNTHESIS},
                    {"role": "user", "content": synthesis_prompt},
                ],
                caller="synthesis",
                log_current_id=log_current_id,
            )
            .choices[0]
            .message.content.strip()
        )
        print(f"[{SYNTH_MODEL}] Sintesis Laporan Final Berhasil.")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"🔴 [DeepSeek Error] Tahap Reasoning Akhir Gagal: {e}")
        result = (
            f"{user_analysis}\n\n"
            f"{merchant_analysis}\n\n"
            f"[WARNING: LLM synthesis gagal — rekomendasi berdasarkan analisis individual.]"
        )

    return {
        "text": result,
        "user_analysis": user_analysis,
        "merchant_analysis": merchant_analysis,
        "structured": _parse_synthesis_sections(result),
        "agent_trace": {
            "user_analyst": user_trace,
            "merchant_analyst": merchant_trace,
        },
    }
