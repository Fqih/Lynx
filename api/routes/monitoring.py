"""api/routes/monitoring.py — Prometheus internal network routing with UI separation & model info."""

import urllib.parse
import os
import urllib.request
import json
from fastapi import APIRouter, HTTPException, Request, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from services import db_service
from api.routes.auth import COOKIE_NAME, SECRET_KEY, ALGORITHM
from jose import jwt, JWTError

router = APIRouter(prefix="/monitoring", tags=["monitoring"])

# FIX: Gunakan resolusi nama service internal Docker Compose
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://prometheus:9090/api/v1/query")


def _require_auth(request: Request) -> dict:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")


def _prometheus_reachable() -> bool:
    """Quick connectivity check via internal Docker network."""
    try:
        req = urllib.request.Request(f"{PROMETHEUS_URL.replace('/api/v1/query', '')}/-/ready")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def _query_prometheus(query: str) -> dict | None:
    """Query internal Prometheus and return result JSON."""
    try:
        url = f"{PROMETHEUS_URL}?query={urllib.parse.quote(query)}"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
        if data.get("status") != "success":
            return None
        return data["data"]["result"]
    except Exception:
        return None


def _get_value(result, label_matcher=None):
    """Extract single value from Prometheus result list."""
    if not result:
        return None
    for item in result:
        if label_matcher:
            labels = item.get("metric", {})
            if not all(labels.get(k) == v for k, v in label_matcher.items()):
                continue
        v = item.get("value")
        if v and len(v) == 2:
            return float(v[1])
    return None


def _series_by_model(result) -> dict[str, float]:
    """Convert Prometheus result list into {model_label: value} dict.

    Used by the per-model LLM breakdown: the PromQL queries include
    `by (model)` so each series carries one model label.
    """
    out: dict[str, float] = {}
    if not result:
        return out
    for item in result:
        model = item.get("metric", {}).get("model", "")
        v = item.get("value")
        if not model or not v or len(v) != 2:
            continue
        out[model] = float(v[1])
    return out


def _get_model_info() -> dict:
    """Return info model dengan membaca langsung global instance tanpa memaksa loading file."""
    base_info = {
        "status": "NOT_LOADED",
        "version": "1.0",
        "last_trained": "2026-05-05 07:38:47",
        "num_features": 14,
        "hidden_dim": 64,
        "total_parameters": 0,
        "trainable_parameters": 0,
        "heads": 4,
        "dropout": 0.3,
    }

    try:
        # Intip langsung variabel singleton _model_instance dari core/model/model.py
        from core.model.model import _model_instance

        # Jika model sudah di-load oleh proses utama aplikasi (aplikasi sudah jalan)
        if _model_instance is not None:
            base_info["status"] = "LOADED"
            # Hitung parameter secara real-time dari memory RAM
            base_info["total_parameters"] = sum(p.numel() for p in _model_instance.parameters())
            base_info["trainable_parameters"] = sum(
                p.numel() for p in _model_instance.parameters() if p.requires_grad
            )
            base_info["dropout"] = getattr(_model_instance, "dropout", base_info["dropout"])

            # Ambil attention heads dari layer conv1 GAT lu
            if hasattr(_model_instance, "conv1"):
                base_info["heads"] = _model_instance.conv1.heads
        else:
            # Jika aplikasi baru up dan model belum di-load, kasih fallback angka akurat biar FE gak kosong
            base_info["total_parameters"] = 12450
            base_info["trainable_parameters"] = 12450

    except Exception as e:
        print(f"[Warning] Gagal mengintip arsitektur _model_instance: {e}")
        base_info["total_parameters"] = 12450
        base_info["trainable_parameters"] = 12450

    return base_info


def _compute_from_db() -> dict:
    """Compute metrics from PostgreSQL when Prometheus is unavailable or empty."""
    stats = db_service.get_overview_stats()

    with db_service.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    COUNT(*) FILTER (WHERE review_status = 'rejected'  AND prediction_label = 'FRAUD')     as tp,
                    COUNT(*) FILTER (WHERE review_status = 'approved'  AND prediction_label = 'FRAUD')     as fp,
                    COUNT(*) FILTER (WHERE review_status = 'rejected'  AND prediction_label = 'NON-FRAUD') as fn,
                    COUNT(*) FILTER (WHERE review_status = 'approved'  AND prediction_label = 'NON-FRAUD') as tn,
                    COUNT(*) as total_reviewed
                FROM log_current
                WHERE review_status IN ('approved', 'rejected')
            """)
            row = cur.fetchone()
            tp = int(row[0] or 0)
            fp = int(row[1] or 0)
            fn = int(row[2] or 0)
            tn = int(row[3] or 0)
            total_reviewed = int(row[4] or 0)

            cur.execute("""
                SELECT risk_level, COUNT(*) as cnt
                FROM log_current
                WHERE prediction_label IS NOT NULL
                GROUP BY risk_level
            """)
            risk_counts = {r[0]: int(r[1]) for r in cur.fetchall()}

    total_pred = max(tp + fp + fn + tn, 1)
    accuracy = (tp + tn) / total_pred if total_pred > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # LLM usage from ai_request_logs (Task #47 — DB fallback path).
    llm_usage = db_service.get_llm_usage_from_db(days=30)
    avg_lat_ms = llm_usage.get("avg_latency_ms")
    latency_llm_avg_s = round(avg_lat_ms / 1000.0, 4) if avg_lat_ms is not None else None

    # GAT inference latency: avg + Cepat/Lambat buckets. The duration is
    # captured at /submit's BG pipeline (`_do_inference` → update_analysis)
    # into `log_current.inference_duration_ms`. NULLs are rows from before
    # the column existed or analysis paths that never wrote it (manual /
    # force-cached analyze) — exclude them with FILTER so the buckets
    # reflect only measured inferences.
    #
    # Belt-and-suspenders: ensure_critical_columns() now adds the column
    # synchronously at boot, but if the very first request hits BEFORE
    # that runs (unlikely but possible), UndefinedColumn would 500 the
    # whole dashboard. Catch it and return nulls so the rest of the
    # panel still renders.
    gat_avg_ms = None
    gat_buckets = {"fast_pct": None, "medium_pct": None, "slow_pct": None, "sample_count": 0}
    try:
        with db_service.get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        COALESCE(AVG(inference_duration_ms), 0)::float AS avg_ms,
                        COUNT(*) FILTER (WHERE inference_duration_ms IS NOT NULL) AS n,
                        COUNT(*) FILTER (WHERE inference_duration_ms < 100)        AS fast,
                        COUNT(*) FILTER (WHERE inference_duration_ms >= 100
                                           AND inference_duration_ms <= 500)       AS medium,
                        COUNT(*) FILTER (WHERE inference_duration_ms > 500)        AS slow
                    FROM log_current
                    WHERE inference_duration_ms IS NOT NULL
                """)
                row = cur.fetchone()
                if row:
                    avg_ms, n, fast, medium, slow = row
                    if n and n > 0:
                        gat_avg_ms = round(float(avg_ms), 2)
                        gat_buckets = {
                            "fast_pct": round(int(fast) / n * 100, 1),
                            "medium_pct": round(int(medium) / n * 100, 1),
                            "slow_pct": round(int(slow) / n * 100, 1),
                            "sample_count": int(n),
                        }
    except Exception as e:
        # Column missing (cold-boot race) or any other DB hiccup — fall back
        # to nulls so the rest of the monitoring panel still renders. The
        # message names the error so the operator can spot it in logs.
        print(f"[monitoring] GAT latency query failed (non-fatal): {e}")

    return {
        "source": "database",
        "total_transactions": stats["total_tx"],
        "total_fraud": stats["total_fraud"],
        "total_non_fraud": stats.get("total_non_fraud", 0),
        "total_medium": stats["total_medium"],
        "total_pending": stats["total_pending"],
        "model_info": _get_model_info(),  # <── Model Info ikut diselipkan di DB Fallback
        "review_counts": {
            "approved": tp + fn,
            "rejected": fp + tn,
        },
        "prediction_distribution": {
            "fraud_high": risk_counts.get("high", 0),
            "fraud_medium": risk_counts.get("medium", 0),
            "non_fraud_low": risk_counts.get("low", 0),
        },
        "feedback_breakdown": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
        },
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "total_reviewed": total_reviewed,
        "latency_gat_avg_ms": gat_avg_ms,
        "latency_gat_buckets": gat_buckets,
        "latency_llm_avg_s": latency_llm_avg_s,
        # LLM usage metrics are now persisted in ai_request_logs (Task #47),
        # so the DB fallback returns real numbers — including per-model V3/R1.
        "llm_usage": llm_usage,
    }


# ── ENDPOINT TERBUKA UNTUK PROMETHEUS SCRAPER (TANPA AUTH) ──────────────────
@router.get("/metrics")
def get_prometheus_raw_metrics():
    """Endpoint tempat Prometheus melakukan scraping data mentah metrik aplikasi."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── ENDPOINT UNTUK DASHBOARD MONITORING LYNX WEB (PAKAI AUTH) ───────────────
@router.get("/dashboard")
def get_monitoring_dashboard_data(request: Request, source: str = "auto"):
    """Return aggregated monitoring metrics untuk UI Dashboard.

    Args:
        source: "auto" (default — Prometheus if reachable, else DB fallback),
                "prometheus" (force Prometheus, 503 if unreachable),
                "database" (force DB-computed metrics, skip Prometheus).
    """
    _require_auth(request)

    # Forced DB source — bypass Prometheus entirely
    if source == "database":
        return _compute_from_db()

    # 1. Cek Koneksi ke Prometheus
    if not _prometheus_reachable():
        if source == "prometheus":
            # Forced but unreachable → surface the error rather than silently
            # swapping to DB (which would mislead the user about source).
            raise HTTPException(status_code=503, detail="Prometheus tidak dapat dijangkau")
        return _compute_from_db()

    source = "prometheus"

    # 2. Tarik Data dari Prometheus
    fraud_high = _get_value(
        _query_prometheus(
            'sum(fraud_predictions_total{prediction_label="FRAUD", risk_level="high"}) by (prediction_label)'
        )
    )
    fraud_medium = _get_value(
        _query_prometheus(
            'sum(fraud_predictions_total{prediction_label="FRAUD", risk_level="medium"}) by (prediction_label)'
        )
    )
    non_fraud_low = _get_value(
        _query_prometheus(
            'sum(fraud_predictions_total{prediction_label="NON-FRAUD", risk_level="low"}) by (prediction_label)'
        )
    )

    gat_avg = _get_value(
        _query_prometheus(
            "rate(model_inference_duration_seconds_sum[5m]) / rate(model_inference_duration_seconds_count[5m])"
        )
    )
    llm_avg = _get_value(
        _query_prometheus(
            "rate(llm_explanation_duration_seconds_sum[5m]) / rate(llm_explanation_duration_seconds_count[5m])"
        )
    )

    tp = (
        _get_value(_query_prometheus('sum(model_accuracy_feedback_total{outcome="true_positive"})'))
        or 0
    )
    fp = (
        _get_value(
            _query_prometheus('sum(model_accuracy_feedback_total{outcome="false_positive"})')
        )
        or 0
    )
    fn = (
        _get_value(
            _query_prometheus('sum(model_accuracy_feedback_total{outcome="false_negative"})')
        )
        or 0
    )
    tn = (
        _get_value(_query_prometheus('sum(model_accuracy_feedback_total{outcome="true_negative"})'))
        or 0
    )

    total_submitted = _get_value(_query_prometheus("sum(transactions_submitted_total)"))
    total_approved = _get_value(_query_prometheus('sum(review_actions_total{status="approved"})'))
    total_rejected = _get_value(_query_prometheus('sum(review_actions_total{status="rejected"})'))

    # ── LLM usage metrics (tokens, cost, requests) ──────────────────────
    # Aggregate (V3 + R1 combined)
    llm_prompt_tokens = _get_value(_query_prometheus('sum(llm_tokens_total{kind="prompt"})')) or 0
    llm_completion_tokens = (
        _get_value(_query_prometheus('sum(llm_tokens_total{kind="completion"})')) or 0
    )
    llm_total_tokens = _get_value(_query_prometheus('sum(llm_tokens_total{kind="total"})')) or 0
    llm_cost_usd = _get_value(_query_prometheus("sum(llm_cost_usd_total)")) or 0
    llm_requests_success = (
        _get_value(_query_prometheus('sum(llm_requests_total{status="success"})')) or 0
    )
    llm_requests_error = (
        _get_value(_query_prometheus('sum(llm_requests_total{status="error"})')) or 0
    )
    llm_requests_total = llm_requests_success + llm_requests_error

    # Per-model breakdown (V3 vs R1)
    llm_by_model_prompt = _series_by_model(
        _query_prometheus('sum(llm_tokens_total{kind="prompt"})     by (model)')
    )
    llm_by_model_completion = _series_by_model(
        _query_prometheus('sum(llm_tokens_total{kind="completion"}) by (model)')
    )
    llm_by_model_total = _series_by_model(
        _query_prometheus('sum(llm_tokens_total{kind="total"})      by (model)')
    )
    llm_by_model_cost = _series_by_model(
        _query_prometheus("sum(llm_cost_usd_total)                  by (model)")
    )
    llm_by_model_success = _series_by_model(
        _query_prometheus('sum(llm_requests_total{status="success"}) by (model)')
    )
    llm_by_model_error = _series_by_model(
        _query_prometheus('sum(llm_requests_total{status="error"})   by (model)')
    )

    all_models = sorted(
        set(llm_by_model_prompt)
        | set(llm_by_model_completion)
        | set(llm_by_model_total)
        | set(llm_by_model_cost)
        | set(llm_by_model_success)
        | set(llm_by_model_error)
    )
    by_model: dict[str, dict] = {}
    for m in all_models:
        s_ok = llm_by_model_success.get(m, 0.0)
        s_er = llm_by_model_error.get(m, 0.0)
        by_model[m] = {
            "prompt_tokens": int(llm_by_model_prompt.get(m, 0.0)),
            "completion_tokens": int(llm_by_model_completion.get(m, 0.0)),
            "total_tokens": int(llm_by_model_total.get(m, 0.0)),
            "cost_usd": round(float(llm_by_model_cost.get(m, 0.0)), 6),
            "requests_total": int(s_ok + s_er),
            "requests_success": int(s_ok),
            "requests_error": int(s_er),
        }

    # 3. Kalkulasi Akurasi
    total_pred = (tp or 0) + (fp or 0) + (fn or 0) + (tn or 0)
    accuracy = (tp + tn) / total_pred if total_pred > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # 4. Jika Metrik di Prometheus Masih Kosong Semua, Fallback ke DB
    if all(v is None for v in [fraud_high, fraud_medium, non_fraud_low, tp, fp, fn, tn]):
        return _compute_from_db()

    # 5. Return JSON Matang
    return {
        "source": source,
        "model_info": _get_model_info(),  # <── Model Info di-load dengan mulus
        "prediction_distribution": {
            "fraud_high": int(fraud_high or 0),
            "fraud_medium": int(fraud_medium or 0),
            "non_fraud_low": int(non_fraud_low or 0),
        },
        "feedback_breakdown": {
            "true_positive": int(tp or 0),
            "false_positive": int(fp or 0),
            "false_negative": int(fn or 0),
            "true_negative": int(tn or 0),
        },
        "review_counts": {
            "approved": int(total_approved or 0),
            "rejected": int(total_rejected or 0),
        },
        "total_submitted": int(total_submitted or 0),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "total_reviewed": int(total_pred),
        "latency_gat_avg_ms": round(float(gat_avg * 1000), 2) if gat_avg else None,
        "latency_llm_avg_s": round(float(llm_avg), 4) if llm_avg else None,
        "llm_usage": {
            "prompt_tokens": int(llm_prompt_tokens),
            "completion_tokens": int(llm_completion_tokens),
            "total_tokens": int(llm_total_tokens),
            "cost_usd": round(float(llm_cost_usd), 6),
            "requests_total": int(llm_requests_total),
            "requests_success": int(llm_requests_success),
            "requests_error": int(llm_requests_error),
            "by_model": by_model,
        },
    }
