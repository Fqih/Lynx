"""core/rate_limit.py — Centralized rate limiting for sensitive endpoints.

Wraps slowapi with a default per-IP limiter. Endpoint-specific limits are
configured via the `RATE_LIMITS` dict and applied in route handlers with
`@limiter.limit(...)`.

If slowapi is not installed (e.g. minimal CI image), we fall back to a no-op
limiter so the app keeps starting.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("lynx.rate_limit")

try:
    from slowapi import Limiter
    from slowapi.util import get_remote_address

    _SLOWAPI_AVAILABLE = True
except Exception:  # pragma: no cover - import-time fallback
    _SLOWAPI_AVAILABLE = False
    logger.warning("slowapi not installed — rate limiting disabled")


# Default key func: per-client IP. When running behind a reverse proxy
# (Caddy / Nginx) you should configure `app.state.limiter_ip_key` via
# ProxyHeaders middleware so we read X-Forwarded-For.
_DEFAULT_KEY = get_remote_address if _SLOWAPI_AVAILABLE else (lambda: "anonymous")


# Sentinel values for endpoint-specific limits. Keep them readable; values
# follow the slowapi syntax "<count>/<period>" where period is a string
# like "second", "minute", "hour", "day".
class Limits:
    LOGIN = "5/minute"  # brute-force protection on auth
    SUBMIT_TX = "30/minute"  # demo form: human-paced, but cap abuse
    ANALYZE_TX = "10/minute"  # inference is expensive — cap per IP
    REVIEW_TX = "60/minute"  # finance reviewer can flip many at once
    GENERATE_SAMP = "20/minute"  # CTGAN sample is moderately heavy
    GENERIC_GET = "120/minute"  # generic safety net for read endpoints


if _SLOWAPI_AVAILABLE:
    limiter: Any = Limiter(
        key_func=_DEFAULT_KEY,
        default_limits=[Limits.GENERIC_GET],
        # `headers_enabled=False` keeps the limiter self-contained without
        # needing every rate-limited route to declare `response: Response`
        # in its signature (slowapi 0.1.10 raises if the param is missing).
        headers_enabled=False,
        strategy="fixed-window",  # simple in-memory counter; swap to redis in prod
    )
else:
    # No-op fallback so route decorators still resolve.
    class _NoopLimiter:
        def limit(self, *_args: Any, **_kwargs: Any):
            def _decorator(fn):  # type: ignore[no-untyped-def]
                return fn

            return _decorator

        def reset(self) -> None:
            return None

    limiter = _NoopLimiter()


def rate_limit_exceeded_handler(_request: Any, exc: Exception) -> Any:
    """Custom JSON 429 handler — slowapi raises RateLimitExceeded."""
    if not _SLOWAPI_AVAILABLE:
        return None
    from fastapi.responses import JSONResponse

    detail = getattr(exc, "detail", str(exc))
    return JSONResponse(
        status_code=429,
        content={"detail": f"Rate limit exceeded: {detail}"},
    )
