"""Unit tests for the rate_limit module."""

from __future__ import annotations

import pytest

from core import rate_limit


def test_limits_constants_are_strings():
    """Every Limits.* constant must be a slowapi-formatted string '<n>/<period>'."""
    for attr in dir(rate_limit.Limits):
        if attr.startswith("_"):
            continue
        val = getattr(rate_limit.Limits, attr)
        if not isinstance(val, str):
            continue
        n, _, period = val.partition("/")
        assert n.isdigit(), f"{attr}={val!r}: count must be integer"
        assert period in {"second", "minute", "hour", "day"}, (
            f"{attr}={val!r}: period must be one of second/minute/hour/day"
        )


def test_limiter_exists():
    """The module must always expose a `limiter` (real or no-op fallback)."""
    assert hasattr(rate_limit, "limiter")
    assert rate_limit.limiter is not None


def test_limiter_limit_decorator_returns_callable():
    """The limiter's .limit() decorator must always return a callable.

    slowapi requires a `request` parameter as the first arg of decorated
    functions. The no-op fallback doesn't enforce this.
    """
    if not rate_limit._SLOWAPI_AVAILABLE:
        pytest.skip("slowapi not installed — testing real decorator behavior skipped")

    @rate_limit.limiter.limit("10/minute")
    def handler(request):
        return "ok"

    assert callable(handler)


def test_rate_limit_exceeded_handler_returns_429_json():
    """Verify the 429 handler produces a JSON response with status 429 (when slowapi is available)."""
    if not rate_limit._SLOWAPI_AVAILABLE:
        pytest.skip("slowapi not installed — 429 handler unavailable in no-op mode")

    from unittest.mock import MagicMock

    exc = MagicMock()
    exc.detail = "10 per 1 minute"
    resp = rate_limit.rate_limit_exceeded_handler(None, exc)
    assert resp is not None
    assert resp.status_code == 429
    body = resp.body.decode()
    assert "Rate limit exceeded" in body
