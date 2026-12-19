"""api/routes/transactions.py — Transaction submission, analysis, and review."""

import math
import time
import threading
import torch
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel

from core.model.model import load_model, get_graph_state
from core.inference.predict import preprocess_transaction
from core.explainer import (
    get_saliency_and_attention,
    get_subgraph,
)
from core.rate_limit import limiter, Limits
from services import db_service, memgraph_service, llm_service
from services.metrics import (
    INFERENCE_TIMER,
    LLM_TIMER,
    FRAUD_PRED_COUNTER,
    TX_SUBMITTED_COUNTER,
    REVIEW_COUNTER,
    ACCURACY_COUNTER,
)

router = APIRouter(prefix="/transactions", tags=["transactions"])

DEVICE = torch.device("cpu")

# ── Thread-safety: serialize mutations to the singleton in-memory live graph ─
# Multiple analyze requests can land at the same time. Each mutates `gs["x"]`,
# `gs["edge_index"]`, `gs["node_to_userid"]`, `gs["next_node_idx"]`. Without
# this lock, two concurrent appends produce an inconsistent graph state.
_graph_state_lock = threading.Lock()


# ── Auth helper ────────────────────────────────────────────────────────────────


def _api_key_ok(candidate: str | None) -> bool:
    """True when `candidate` matches one of LYNX_API_KEYS (comma-separated)."""
    import hmac
    import os

    if not candidate:
        return False
    keys = [k.strip() for k in os.getenv("LYNX_API_KEYS", "").split(",") if k.strip()]
    return any(hmac.compare_digest(candidate, k) for k in keys)


def _require_auth(request: Request) -> dict:
    from api.routes.auth import COOKIE_NAME, SECRET_KEY, ALGORITHM
    from jose import jwt, JWTError

    # Machine-to-machine clients (your payment system) authenticate with
    # `X-API-Key` instead of a browser cookie.
    if _api_key_ok(request.headers.get("x-api-key")):
        return {"sub": "api-key", "role": "service"}

    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")


def _get_threshold() -> float:
    import json
    from pathlib import Path

    path = Path(__file__).parent.parent.parent / "config" / "thresholds.json"
    with open(path) as f:
        return float(json.load(f).get("GAT", 0.5))


def _get_risk_level(confidence: float) -> str:
    if confidence >= 0.75:
        return "high"
    elif confidence >= 0.40:
        return "medium"
    return "low"


# ── Schemas ────────────────────────────────────────────────────────────────────


class SubmitBody(BaseModel):
    user_id: int
    merchant_name: str
    amount: float
    hour: int
    mcc: float = 0.0
    zip: float = 0.0
    is_online: bool = False
    use_chip: bool = True
    has_error: bool = False


class ReviewBody(BaseModel):
    status: str  # "approved" or "rejected"


# ── Routes ─────────────────────────────────────────────────────────────────────


@router.post("/submit")
@limiter.limit(Limits.SUBMIT_TX)
def submit_transaction(request: Request, body: SubmitBody, background_tasks: BackgroundTasks):
    """Submit transaksi baru dari demo user. Submit = kirim saja.

    User intent: the demo UI should be able to fill + submit a form
    instantly and move on to the next entry. Heavy work (Memgraph sync,
    GAT inference, DeepSeek LLM explanation) MUST NOT block the submit
    response.

    What runs synchronously here:
      1. Auth check (cheap).
      2. ONE Postgres INSERT into `log_current` to reserve a `log_id`
         (~5ms on Azure PG; the only thing the request must do before
         returning so the polling client has a stable identifier).

    Everything else — fetching `user_tx_count` + `merchant_fraud_rate`,
    Memgraph sync, GAT inference, saliency/attention, LLM explanation,
    persisting back to `log_current` — runs in a single `BackgroundTask`
    via `_submit_pipeline_bg`. The browser gets the response before any
    of it begins.
    """
    _require_auth(request)

    import datetime

    now = datetime.datetime.now()
    day_of_week = now.weekday()
    is_weekend = 1 if day_of_week >= 5 else 0

    tx_data = {
        "user_id": body.user_id,
        "merchant_name": body.merchant_name,
        "amount_log": round(math.log1p(body.amount), 6),
        "time_delta_log": 0.0,
        "hour": body.hour,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "mcc": body.mcc,
        "zip": body.zip,
        "is_online": 1 if body.is_online else 0,
        "use_chip": 1 if body.use_chip else 0,
        "has_error": 1 if body.has_error else 0,
        "user_tx_count": 0,  # refreshed by BG pipeline
        "merchant_fraud_rate": 0.0,  # refreshed by BG pipeline
    }

    log_id = db_service.insert_log(tx_data)

    # Defer EVERYTHING else to background so the demo submit is just
    # a "send". The polling UI receives the `log_id` immediately and
    # starts a 3s poll for the analysis fields.
    background_tasks.add_task(_submit_pipeline_bg, log_id, body)

    TX_SUBMITTED_COUNTER.inc()
    return {"success": True, "log_id": log_id, "auto_analyze": True}


def _submit_pipeline_bg(log_id: int, body: SubmitBody) -> None:
    """All work that used to be inline in `submit_transaction`.

    Steps:
      1. Memgraph MERGE so the graph reflects the new edge BEFORE the
         inference pipeline runs (otherwise the BFS / degree queries see
         a 30s-old summary). Non-fatal — if Memgraph is down we still
         run inference against Postgres fallbacks (handled inside
         `transactions.py:230-260`).
      2. Run the shared `_do_inference` body (GAT + saliency/attention +
         Memgraph traces + DeepSeek LLM + DB persist).

    Failures at any step are isolated — a Memgraph crash must not block
    inference, and an inference crash must not be a 500 to the demo
    user (the response was already sent when this BG task runs).
    """
    try:
        # 1. Memgraph MERGE. Non-fatal: the row is already in
        # `log_current`; the next boot's populate_from_postgres_if_empty
        # will reconcile against Memgraph if the merge was lost.
        try:
            memgraph_service.insert_new_transaction(
                {
                    "user_id": body.user_id,
                    "merchant_name": body.merchant_name,
                    "amount": body.amount,
                    "hour": body.hour,
                    "mcc": body.mcc,
                    "is_online": body.is_online,
                },
                user_fraud_rate=0.0,
                merch_fraud_rate=0.0,
            )
        except Exception as mg_err:
            print(f"[submit-bg] memgraph sync failed (non-fatal): {mg_err}")

        # 2. Inference (GAT + saliency + Memgraph + LLM + persist).
        # `_do_inference` itself fetches live `user_fraud_rate` from
        # `db_service` and accepts the row's `merchant_fraud_rate` /
        # `user_tx_count` snapshots. Slight feature staleness (~1ms old
        # at submit time) is the deliberate trade for an instant
        # demo-submit response.
        _do_inference(log_id)
    except Exception as e:
        import traceback

        print(f"[submit-bg] log_id={log_id} failed: {e}")
        traceback.print_exc()


def _do_inference(log_id: int) -> dict:
    """Full GAT + saliency + Memgraph traces + LLM inference + DB persist.

    Shared body for `analyze_transaction` (manual route) and the submit
    background task `_run_inference_safe`. Returning the same payload as
    analyze's non-cache path keeps both call sites identical — there's no
    risk of the background path drifting away from the manual one.

    Raises `ValueError("transaction ... not found")` if the row vanished
    between submit and analyze. The analyze route maps that to 404; the
    background task just logs and moves on.
    """
    tx = db_service.get_transaction(log_id)
    if not tx:
        raise ValueError(f"transaction {log_id} not found")

    # FIX: amount_log sudah di-log saat submit.
    # Reverse dengan math.expm1 supaya preprocess_transaction tidak double-log.
    amount_raw = math.expm1(tx["amount_log"]) if tx["amount_log"] else 0.0

    tx_input = {
        "user_id": tx["user_id"],
        "merchant_name": tx["merchant_name"],
        "amount": amount_raw,  # ← raw amount, bukan log
        "hour": tx["hour"],
        "mcc": tx["mcc"] or 0.0,
        "zip": tx["zip"] or 0.0,
        "is_online": bool(tx["is_online"]),
        "use_chip": bool(tx["use_chip"]),
        "has_error": bool(tx["has_error"]),
    }

    # ── 1. GAT Inference ────────────────────────────────────────────────────
    t0 = time.time()
    gs = get_graph_state()

    x, edge_index, node_idx, node_to_userid = preprocess_transaction(tx_input)

    sub_x, sub_edge_index, sub_node_idx, sub_nodes = get_subgraph(
        node_idx, edge_index, x, num_hops=1, max_neighbors=50
    )
    sub_node_to_userid = {
        local_idx: node_to_userid[global_idx]
        for local_idx, global_idx in enumerate(sub_nodes)
        if global_idx in node_to_userid
    }

    model = load_model()
    with torch.inference_mode():
        out = model(sub_x.to(DEVICE), sub_edge_index.to(DEVICE))

    probs = torch.exp(out)
    fraud_prob = probs[sub_node_idx, 1].item()
    confidence_score = round(float(fraud_prob), 4)
    risk_level = _get_risk_level(confidence_score)
    threshold = _get_threshold()
    prediction_label = "FRAUD" if fraud_prob > threshold else "NON-FRAUD"

    t_inf = time.time() - t0
    INFERENCE_TIMER.observe(t_inf)

    # ── 2. Saliency & Attention + Memgraph traces (PARALLEL) ──────────────────
    _executor = ThreadPoolExecutor(max_workers=5)

    def _explain_task():
        # Single forward pass → saliency (gradient) + attention (alpha).
        # Halves GATConv forward calls vs the previous 2-task split.
        try:
            return get_saliency_and_attention(
                model,
                sub_node_idx,
                sub_x,
                sub_edge_index,
                gs["feature_cols"],
                sub_node_to_userid,
            )
        except Exception as e:
            print(f"[Explain] failed: {e}")
            return ({}, {})

    def _memgraph_user_task():
        try:
            return memgraph_service.trace_user_memgraph(tx["user_id"])
        except Exception as e:
            print(f"[Memgraph] trace_user failed: {e}")
            return "[Memgraph unavailable]"

    def _bfs_task():
        try:
            return memgraph_service.get_bfs_neighbors(tx["user_id"], depth=2)
        except Exception as e:
            print(f"[BFS] failed: {e}")
            return "[BFS unavailable]"

    def _pagerank_task():
        try:
            return memgraph_service.get_pagerank_scores(tx["user_id"], tx["merchant_name"])
        except Exception as e:
            print(f"[PageRank] failed: {e}")
            return "[PageRank unavailable]"

    f_explain, f_memgraph, f_bfs, f_pagerank = [
        _executor.submit(f)
        for f in [
            _explain_task,
            _memgraph_user_task,
            _bfs_task,
            _pagerank_task,
        ]
    ]
    saliency, attention = f_explain.result()
    memgraph_trace = f_memgraph.result()
    bfs_neighbors = f_bfs.result()
    pagerank_scores = f_pagerank.result()
    _executor.shutdown(wait=True)

    # ── 3. Get merchant data for LLM ──────────────────────────────────────────
    merchant_fraud_rate = float(tx.get("merchant_fraud_rate") or 0.0)
    merchant_mcc = str(tx.get("mcc") or "")
    try:
        merchant_tx_history = db_service.get_merchant_tx_history(tx["merchant_name"])
    except Exception:
        merchant_tx_history = []

    # Get user fraud rate from PostgreSQL
    try:
        user_fraud_rate, _ufr_source = db_service.get_user_fraud_rate(tx["user_id"])
    except Exception as e:
        print(f"[User fraud rate] failed: {e}")
        user_fraud_rate = 0.0

    # ── 4. 3-stage LLM explanation ───────────────────────────────────────────
    t_llm = time.time()
    llm_result = llm_service.generate_explanation(
        user_id=tx["user_id"],
        merchant_name=tx["merchant_name"],
        classification=prediction_label,
        saliency=saliency,
        attention=attention,
        memgraph_trace=memgraph_trace,
        bfs_neighbors=bfs_neighbors,
        pagerank_scores=pagerank_scores,
        merchant_fraud_rate=merchant_fraud_rate,
        merchant_mcc=merchant_mcc,
        merchant_tx_history=merchant_tx_history,
        user_fraud_rate=user_fraud_rate,
        confidence_score=confidence_score,
        log_current_id=log_id,
    )
    LLM_TIMER.observe(time.time() - t_llm)

    # generate_explanation now returns a dict with text + agent_trace.
    # Keep `ai_explanation` as the final synthesized text so DB storage stays
    # backward-compatible, and propagate the trace separately.
    ai_explanation = llm_result["text"] if isinstance(llm_result, dict) else llm_result
    user_analysis = llm_result.get("user_analysis", "") if isinstance(llm_result, dict) else ""
    merchant_analysis = (
        llm_result.get("merchant_analysis", "") if isinstance(llm_result, dict) else ""
    )
    agent_trace = llm_result.get("agent_trace", {}) if isinstance(llm_result, dict) else {}

    # ── 5. Selalu simpan ke DB (tidak dalam try yang bisa skip) ────────────────
    # Persist saliency/attention/agent_trace as JSONB so the detail page
    # can re-render the visualizations when re-loaded without re-analyzing.
    db_service.update_analysis(
        log_id=log_id,
        prediction_label=prediction_label,
        confidence_score=confidence_score,
        risk_level=risk_level,
        ai_explanation=ai_explanation,
        saliency=saliency,
        attention=attention,
        agent_trace=agent_trace,
        inference_duration_ms=round(t_inf * 1000, 2),
    )
    db_service.mark_notified(log_id)

    FRAUD_PRED_COUNTER.labels(
        prediction_label=prediction_label,
        risk_level=risk_level,
    ).inc()

    # Mark edge as fraud in Memgraph if classification is FRAUD
    if prediction_label == "FRAUD":
        memgraph_service.mark_transaction_fraud(tx["user_id"], tx["merchant_name"])

    # Sync updated fraud rates back to Memgraph
    memgraph_service.sync_node_fraud_rates(
        user_id=tx["user_id"],
        merchant_name=tx["merchant_name"],
        user_fr=user_fraud_rate,
        merch_fr=merchant_fraud_rate,
    )

    return {
        "log_id": log_id,
        "node_idx": node_idx,
        "prediction_label": prediction_label,
        "confidence_score": confidence_score,
        "risk_level": risk_level,
        "saliency": saliency,
        "attention": attention,
        "bfs_neighbors": bfs_neighbors,
        "pagerank_scores": pagerank_scores,
        "ai_explanation": ai_explanation,
        "user_analysis": user_analysis,
        "merchant_analysis": merchant_analysis,
        "agent_trace": agent_trace,
        "memgraph_trace": memgraph_trace,
        "inference_time_s": round(t_inf, 4),
        "cached": False,
    }


@router.get("/unread")
def get_unread(request: Request):
    _require_auth(request)
    return db_service.get_unread_transactions()


@router.get("/all")
def get_all(request: Request, page: int = 1, per_page: int = 100):
    """Paginated: page=1&per_page=100 default. Max per_page=500."""
    _require_auth(request)
    if per_page > 500:
        per_page = 500
    rows, total = db_service.get_all_transactions(page=page, per_page=per_page)
    return {
        "rows": rows,
        "total": total,
        "page": page,
        "per_page": per_page,
        "pages": (total + per_page - 1) // per_page,
    }


@router.get("/{log_id}")
def get_transaction(log_id: int, request: Request):
    _require_auth(request)
    tx = db_service.get_transaction(log_id)
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found")
    # Combine the 3 follow-up queries into a single connection round-trip —
    # was 3x Azure Postgres latency (~300-700ms total) before this change.
    history, user_fraud_rate, fraud_rate_source = db_service.get_tx_detail_bundle(tx["user_id"])
    return {
        **tx,
        "user_history": history,
        "user_fraud_rate": user_fraud_rate,
        "fraud_rate_source": fraud_rate_source,
    }


@router.post("/{log_id}/analyze")
@limiter.limit(Limits.ANALYZE_TX)
def analyze_transaction(request: Request, log_id: int, force: bool = False):
    """GAT inference → saliency → attention → LLM → simpan ke DB.

    Cached: kalau `log_current` sudah punya prediction_label + saliency_json +
    attention_json + agent_trace_json + ai_explanation, langsung kembalikan
    dari DB tanpa inference/LLM (DeepSeek ~30-60s). Override dengan `?force=true`.
    """
    _require_auth(request)

    try:
        tx = db_service.get_transaction(log_id)
        if not tx:
            raise HTTPException(status_code=404, detail="Transaction not found")

        # ── Cache hit: semua field analisis sudah ada di DB ─────────────────
        if (
            not force
            and tx.get("prediction_label")
            and tx.get("saliency_json")
            and tx.get("attention_json")
            and tx.get("ai_explanation")
        ):
            print(f"[Analyze] log_id={log_id} cache hit → skip GAT + LLM")
            return {
                "log_id": log_id,
                "node_idx": None,
                "prediction_label": tx["prediction_label"],
                "confidence_score": tx.get("confidence_score"),
                "risk_level": tx.get("risk_level"),
                "saliency": tx["saliency_json"],
                "attention": tx["attention_json"],
                "bfs_neighbors": "",
                "pagerank_scores": "",
                "ai_explanation": tx["ai_explanation"],
                "user_analysis": "",
                "merchant_analysis": "",
                "agent_trace": tx.get("agent_trace_json", {}),
                "memgraph_trace": "",
                "inference_time_s": 0.0,
                "cached": True,
            }

        # Delegate to the shared module-level helper so the submit
        # background task (`_run_inference_safe`) runs the exact same
        # pipeline. See `_do_inference` above for the full body.
        return _do_inference(log_id)
    except HTTPException:
        raise
    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.patch("/{log_id}/review")
@limiter.limit(Limits.REVIEW_TX)
def review_transaction(request: Request, log_id: int, body: ReviewBody):
    """ACC atau REJECT transaksi medium risk."""
    _require_auth(request)

    status = body.status.lower()
    if status not in ("approved", "rejected"):
        raise HTTPException(status_code=400, detail="status harus 'approved' atau 'rejected'")

    tx = db_service.get_transaction(log_id)
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found")

    db_service.update_review(log_id, status)
    REVIEW_COUNTER.labels(status=status).inc()

    # Accuracy feedback
    # UI semantics: "approved" = "Setujui Transaksi" (transaction OK, NOT fraud),
    #               "rejected" = "Tolak Transaksi" (transaction fraud, blocked).
    # So TP = model flagged FRAUD AND finance blocked (rejected).
    pred = tx.get("prediction_label", "")
    if status == "rejected" and pred == "FRAUD":
        outcome = "true_positive"
    elif status == "approved" and pred == "FRAUD":
        outcome = "false_positive"
    elif status == "rejected" and pred == "NON-FRAUD":
        outcome = "false_negative"
    elif status == "approved" and pred == "NON-FRAUD":
        outcome = "true_negative"
    else:
        outcome = "unknown"

    if outcome != "unknown":
        ACCURACY_COUNTER.labels(outcome=outcome).inc()

    return {"success": True}
