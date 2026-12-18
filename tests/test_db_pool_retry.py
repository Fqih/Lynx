"""tests/test_db_pool_retry.py — Connection-pool exhaustion waits, then gives up.

The /submit background pipeline issues ~5 sequential Postgres round-trips
per request. Under bursty demo traffic (1 click / second is realistic)
the default `maxconn=10` saturates quickly — psycopg2 raises PoolError
the moment every connection is checked out. We don't queue; we don't want
the demo submit to 500 because another inference is mid-flight.

The fix is `_getconn_with_retry`: poll getconn() with a small sleep for
up to `_GETCONN_WAIT_S` seconds before raising. If a free connection
appears during the wait, the next request reuses it instead of 500-ing.

These tests guard that behavior against regressions.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest
from psycopg2 import pool as pg_pool

from services import db_service


def test_getconn_with_retry_returns_immediately_when_pool_has_capacity():
    """Happy path: pool has a free connection, no wait, no retry."""
    fake_pool = MagicMock()
    fake_conn = MagicMock()
    fake_pool.getconn.return_value = fake_conn

    out = db_service._getconn_with_retry(fake_pool)

    assert out is fake_conn
    fake_pool.getconn.assert_called_once_with()


def test_getconn_with_retry_waits_then_returns_when_conn_freed():
    """PoolError on the first call, success on the second → returns
    without raising. This is the burst-absorbing behavior the fix adds."""
    fake_pool = MagicMock()
    fake_conn = MagicMock()
    # First call raises (full), second call returns a connection (one freed).
    fake_pool.getconn.side_effect = [pg_pool.PoolError("full"), fake_conn]

    t0 = time.monotonic()
    out = db_service._getconn_with_retry(fake_pool)
    elapsed = time.monotonic() - t0

    assert out is fake_conn
    assert fake_pool.getconn.call_count == 2
    # Should sleep at least one poll interval between attempts but well
    # under the configured wait window.
    assert elapsed >= db_service._GETCONN_POLL_S
    assert elapsed < db_service._GETCONN_WAIT_S


def test_getconn_with_retry_raises_after_wait_window(monkeypatch):
    """If the pool is exhausted for the full wait window, PoolError still
    surfaces — this is intentional. A real leak must be loud, not silent.
    """
    fake_pool = MagicMock()
    fake_pool.getconn.side_effect = pg_pool.PoolError("full")

    # Shrink the wait window so the test runs in milliseconds.
    monkeypatch.setattr(db_service, "_GETCONN_WAIT_S", 0.2)
    monkeypatch.setattr(db_service, "_GETCONN_POLL_S", 0.02)

    t0 = time.monotonic()
    with pytest.raises(pg_pool.PoolError):
        db_service._getconn_with_retry(fake_pool)
    elapsed = time.monotonic() - t0

    # Should have polled for ~200ms before giving up — confirms it actually
    # waited (didn't raise immediately, didn't spin in a tight loop).
    assert 0.15 <= elapsed <= 0.6, f"unexpected elapsed {elapsed:.3f}s"
    assert fake_pool.getconn.call_count >= 2


def test_get_conn_uses_pool_module_default_maxconn(monkeypatch):
    """Pool initialization honors POSTGRES_POOL_MAXCONN (or default 50).

    Regression guard: if somebody reverts to a hardcoded maxconn=10, the
    demo submit will 500 again under burst.
    """
    # Drop any cached pool so _get_pool re-initializes.
    monkeypatch.setattr(db_service, "_connection_pool", None)
    monkeypatch.setattr(db_service, "_POOL_MAXCONN", 50)

    captured = {}

    def _fake_pool_ctor(minconn, maxconn, **kwargs):
        captured["maxconn"] = maxconn
        return MagicMock()

    monkeypatch.setattr(pg_pool, "ThreadedConnectionPool", _fake_pool_ctor)

    db_service._get_pool()
    assert captured["maxconn"] == 50
