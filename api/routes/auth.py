"""api/routes/auth.py — JWT-based login/logout with rate limiting."""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from jose import JWTError, jwt
from pydantic import BaseModel

from dotenv import load_dotenv

from core.rate_limit import limiter, Limits

load_dotenv()

router = APIRouter(prefix="/auth", tags=["auth"])

# ── Configuration ─────────────────────────────────────────────────────────────

SECRET_KEY = os.getenv("SECRET_KEY")
if not SECRET_KEY:
    raise EnvironmentError(
        "SECRET_KEY harus ada di environment variable "
        "(JWT_SECRET/SECRET_KEY) — production safety check"
    )

ALGORITHM = "HS256"
COOKIE_NAME = "lynx_token"
COOKIE_MAX_AGE = 3600 * 8  # 8 hours

# In production (HTTPS) the cookie MUST be marked Secure so it never leaks
# over HTTP. Allow opt-out for local dev where HTTPS isn't available.
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true").lower() in {"1", "true", "yes"}


# ── Schemas ───────────────────────────────────────────────────────────────────


class LoginBody(BaseModel):
    username: str
    password: str


# ── Helpers ───────────────────────────────────────────────────────────────────


def _create_token(payload: dict) -> str:
    return jwt.encode(
        {**payload, "exp": datetime.utcnow() + timedelta(hours=8)},
        SECRET_KEY,
        algorithm=ALGORITHM,
    )


def _issue_cookie(response: JSONResponse, token: str) -> JSONResponse:
    """Attach the JWT cookie with secure-by-default settings."""
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=COOKIE_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=COOKIE_SECURE,
        path="/",
    )
    return response


# ── Routes ────────────────────────────────────────────────────────────────────


@router.post("/login")
@limiter.limit(Limits.LOGIN)
def login(request: Request, body: LoginBody):
    """Authenticate user and set JWT cookie. Rate-limited per IP."""
    demo_user = os.getenv("DEMO_USERNAME", "")
    demo_pass = os.getenv("DEMO_PASSWORD", "")
    dash_user = os.getenv("DASHBOARD_USERNAME", "")
    dash_pass = os.getenv("DASHBOARD_PASSWORD", "")

    if not demo_user or not dash_user:
        raise HTTPException(
            status_code=503,
            detail="Auth credentials not configured on server",
        )

    if body.username == demo_user and body.password == demo_pass:
        token = _create_token({"sub": body.username, "role": "demo"})
        response = JSONResponse({"redirect": "/demo"})
        return _issue_cookie(response, token)

    if body.username == dash_user and body.password == dash_pass:
        token = _create_token({"sub": body.username, "role": "dashboard"})
        response = JSONResponse({"redirect": "/dashboard"})
        return _issue_cookie(response, token)

    # Use the same response shape regardless of which credential failed to
    # avoid leaking which usernames exist.
    raise HTTPException(status_code=401, detail="Invalid credentials")


@router.post("/logout")
def logout():
    """Invalidate the auth cookie. POST (not GET) to avoid CSRF amplification."""
    response = JSONResponse({"redirect": "/"})
    response.delete_cookie(COOKIE_NAME, path="/")
    return response


@router.get("/me")
def me(request: Request):
    """Return current user info from JWT cookie."""
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return {"username": payload.get("sub"), "role": payload.get("role")}
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
