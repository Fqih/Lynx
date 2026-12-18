"""api/routes/model.py — GAT model status, drift check, and retrain trigger."""

import json
import time
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request

from api.routes.auth import COOKIE_NAME, SECRET_KEY, ALGORITHM
from jose import jwt, JWTError

router = APIRouter(prefix="/model", tags=["model"])

BASE_DIR = Path(__file__).parent.parent.parent.resolve()


# ── Auth helper ────────────────────────────────────────────────────────────────
def _require_auth(request: Request) -> dict:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")


# ── Drift computation ─────────────────────────────────────────────────────────
def _compute_drift() -> float:
    """Compute drift score: seberapa jauh prediction distribution menyimpang dari review feedback.

    Logic:
    - Ambil rasio TP/(TP+FP) (precision-driven review) vs rasio fraud dalam data training
    - Jika precision review jauh berbeda dari fraud ratio training, model menyimpang
    - Return 0.0-1.0 (0 = stabil, 1 = perlu retrain urgent)

    Untuk sementara, hitung dari DB:
    - Jika review yang disetujui fraud >> disetujui non-fraud → model OVER-predict fraud
    - Jika review yang disetujui non-fraud >> disetujui fraud → model OVER-predict non-fraud
    """
    try:
        from services import db_service

        with db_service.get_conn() as conn:
            with conn.cursor() as cur:
                # Review approved → finance agrees with model prediction
                cur.execute("""
                    SELECT
                        COUNT(*) FILTER (WHERE prediction_label = 'FRAUD' AND review_status = 'approved') AS model_fraud_approved,
                        COUNT(*) FILTER (WHERE prediction_label = 'NON-FRAUD' AND review_status = 'approved') AS model_nonfraud_approved,
                        COUNT(*) FILTER (WHERE prediction_label = 'FRAUD') AS total_fraud_pred,
                        COUNT(*) FILTER (WHERE prediction_label = 'NON-FRAUD') AS total_nonfraud_pred,
                        COUNT(*) FILTER (WHERE review_status IN ('approved','rejected')) AS total_reviewed
                    FROM log_current
                """)
                row = cur.fetchone()

                total_reviewed = int(row[4] or 0)
                model_fraud_approved = int(row[0] or 0)
                model_nonfraud_approved = int(row[1] or 0)
                total_fraud_pred = int(row[2] or 0)
                total_nonfraud_pred = int(row[3] or 0)

        if total_reviewed < 10:
            return 0.0  # belum cukup data

        # Precision yang disetujui finance
        approved_fraud = model_fraud_approved or 0
        approved_nonfraud = model_nonfraud_approved or 0

        precision = (
            approved_fraud / (approved_fraud + approved_nonfraud)
            if (approved_fraud + approved_nonfraud) > 0
            else 0.5
        )

        # Baseline: apakah model banyak predict fraud?
        total_pred = (total_fraud_pred or 1) + (total_nonfraud_pred or 1)
        fraud_ratio = (total_fraud_pred or 0) / total_pred

        # Drift = |precision - fraud_ratio|
        drift = abs(precision - fraud_ratio)
        return min(drift, 1.0)

    except Exception:
        return 0.0


# ── Endpoints ─────────────────────────────────────────────────────────────────
@router.get("/status")
def get_model_status(request: Request):
    """Return model metadata: version, last trained, drift score, architecture."""
    _require_auth(request)

    # Load model config
    config_path = BASE_DIR / "models" / "gat_model_config.json"
    if not config_path.exists():
        raise HTTPException(status_code=404, detail="Model config not found")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    # Model file metadata
    weights_path = BASE_DIR / "models" / "gat_fraud_model.pth"
    last_trained = "Unknown"
    if weights_path.exists():
        mtime = weights_path.stat().st_mtime
        last_trained = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))

    # Drift score
    drift_score = _compute_drift()

    return {
        "status": "LOADED",
        "model_version": cfg.get("version", "1.0"),
        "last_trained": last_trained,
        "num_features": cfg.get("in_channels", 14),
        "hidden_dim": cfg.get("hidden3", 48),
        "drift_score": round(drift_score, 4),
        "architecture": {
            "in_channels": cfg.get("in_channels"),
            "hidden1": cfg.get("hidden1"),
            "hidden2": cfg.get("hidden2"),
            "hidden3": cfg.get("hidden3"),
            "heads1": cfg.get("heads1"),
            "heads2": cfg.get("heads2"),
            "dropout": cfg.get("dropout"),
        },
    }
