"""api/routes/audit.py — Read-only audit trail endpoints."""

import csv
import io
from datetime import date, datetime
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from services import db_service
from api.routes.auth import COOKIE_NAME, SECRET_KEY, ALGORITHM
from jose import jwt, JWTError

router = APIRouter(prefix="/audit", tags=["audit"])

_REVIEWERS_CACHE: dict = {"data": None, "ts": 0.0}
_REVIEWERS_TTL_SEC = 300


def _require_auth(request: Request) -> dict:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")


def _parse_date(s: str | None, field: str) -> str | None:
    if s is None:
        return None
    try:
        # Accept YYYY-MM-DD only; reject datetimes to keep range checks honest
        date.fromisoformat(s)
        return s
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"{field} must be ISO YYYY-MM-DD",
        )


@router.get("/reviewers")
def get_reviewers(request: Request):
    """Distinct reviewed_by values; cached 5 min in-process."""
    _require_auth(request)
    import time

    now = time.time()
    if _REVIEWERS_CACHE["data"] is None or (now - _REVIEWERS_CACHE["ts"]) > _REVIEWERS_TTL_SEC:
        _REVIEWERS_CACHE["data"] = db_service.get_audit_reviewers()
        _REVIEWERS_CACHE["ts"] = now
    return {"reviewers": _REVIEWERS_CACHE["data"]}


@router.get("/transactions")
def get_transactions(
    request: Request,
    q: str | None = None,
    risk_level: str | None = None,
    prediction_label: str | None = None,
    review_status: str | None = None,
    reviewer: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    page: int = 1,
    per_page: int = 50,
):
    _require_auth(request)

    # Enum validation upfront — clearer error messages than 500 later
    if risk_level is not None and risk_level not in {"low", "medium", "high"}:
        raise HTTPException(
            status_code=400,
            detail="risk_level must be low/medium/high",
        )
    if prediction_label is not None and prediction_label not in {"FRAUD", "NON-FRAUD"}:
        raise HTTPException(
            status_code=400,
            detail="prediction_label must be FRAUD or NON-FRAUD",
        )
    if review_status is not None and review_status not in {"approved", "rejected"}:
        raise HTTPException(
            status_code=400,
            detail="review_status must be approved or rejected",
        )

    df = _parse_date(date_from, "date_from")
    dt = _parse_date(date_to, "date_to")

    rows, total = db_service.get_audit_transactions(
        q=q,
        risk_level=risk_level,
        prediction_label=prediction_label,
        review_status=review_status,
        reviewer=reviewer,
        date_from=df,
        date_to=dt,
        page=page,
        per_page=per_page,
    )

    pp = max(1, min(200, int(per_page)))
    pg = max(1, int(page))
    pages = (total + pp - 1) // pp if total > 0 else 0

    return {
        "rows": rows,
        "total": total,
        "page": pg,
        "per_page": pp,
        "pages": pages,
    }


EXPORT_CAP = 10_000


@router.get("/export.csv")
def export_csv(
    request: Request,
    q: str | None = None,
    risk_level: str | None = None,
    prediction_label: str | None = None,
    review_status: str | None = None,
    reviewer: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
):
    """Stream all matching rows as CSV (max EXPORT_CAP)."""
    _require_auth(request)

    # Same enum validation as JSON endpoint
    if risk_level is not None and risk_level not in {"low", "medium", "high"}:
        raise HTTPException(status_code=400, detail="risk_level must be low/medium/high")
    if prediction_label is not None and prediction_label not in {"FRAUD", "NON-FRAUD"}:
        raise HTTPException(status_code=400, detail="prediction_label must be FRAUD or NON-FRAUD")
    if review_status is not None and review_status not in {"approved", "rejected"}:
        raise HTTPException(status_code=400, detail="review_status must be approved or rejected")

    df = _parse_date(date_from, "date_from")
    dt = _parse_date(date_to, "date_to")

    rows, total = db_service.get_audit_transactions(
        q=q,
        risk_level=risk_level,
        prediction_label=prediction_label,
        review_status=review_status,
        reviewer=reviewer,
        date_from=df,
        date_to=dt,
        page=1,
        per_page=EXPORT_CAP,
    )

    if total > EXPORT_CAP:
        raise HTTPException(
            status_code=413,
            detail=f"export too large ({total} rows) — refine filter (max {EXPORT_CAP})",
        )

    def _stream():
        buf = io.StringIO()
        writer = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(
            [
                "log_id",
                "user_id",
                "merchant_name",
                "amount",
                "prediction_label",
                "confidence_score",
                "risk_level",
                "review_status",
                "reviewed_by",
                "reviewed_at",
                "ai_explanation",
            ]
        )
        yield buf.getvalue()
        buf.seek(0)
        buf.truncate(0)

        for r in rows:
            writer.writerow(
                [
                    r["log_id"],
                    r["user_id"],
                    r["merchant_name"],
                    r["amount"],
                    r["prediction_label"],
                    r["confidence_score"],
                    r["risk_level"],
                    r["review_status"],
                    r["reviewed_by"],
                    r["reviewed_at"],
                    r.get("ai_explanation") or "",
                ]
            )
            yield buf.getvalue()
            buf.seek(0)
            buf.truncate(0)

    today = datetime.utcnow().strftime("%Y-%m-%d")
    return StreamingResponse(
        _stream(),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="lynx-audit-{today}.csv"',
        },
    )
