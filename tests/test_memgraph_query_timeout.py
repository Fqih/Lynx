"""tests/test_memgraph_query_timeout.py — _run_query has hard wall-clock timeout.

Bug repro: Neo4j Python driver's `session.run()` does not enforce a per-query
timeout, so a slow/unresponsive Memgraph would hang the dashboard endpoint
indefinitely. Fix: wrap `_run_query` in a ThreadPoolExecutor with a 3s cap.
On overrun, kill the driver so the next call reconnects fresh.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest


def test_query_times_out_and_kills_driver():
    """Hanging session.run() → TimeoutError raised, driver close() called."""
    fake_driver = MagicMock()

    def _hang_session():
        # session.run() that blocks forever — never returns
        s = MagicMock()
        s.__enter__.return_value.run.return_value = None
        # block by sleeping past the test's timeout budget
        time.sleep(5)
        return s

    fake_driver.session.side_effect = _hang_session
    with (
        patch("services.memgraph_service._get_driver", return_value=fake_driver),
        patch("services.memgraph_service.close_driver") as fake_close,
    ):
        from services import memgraph_service

        # Lower the timeout so the test runs fast
        with patch.object(memgraph_service, "_QUERY_TIMEOUT_SEC", 0.5):
            with pytest.raises(TimeoutError, match="memgraph query"):
                memgraph_service._run_query("MATCH (n) RETURN n")
        # Driver must have been closed so the next call reconnects fresh
        fake_close.assert_called_once()


def test_query_returns_normally_when_fast():
    """Normal query under budget returns results, no close_driver call."""
    fake_driver = MagicMock()
    fake_record = {"userId": 42}
    fake_session = MagicMock()
    fake_session.__enter__.return_value.run.return_value = [fake_record]
    fake_driver.session.return_value = fake_session

    with (
        patch("services.memgraph_service._get_driver", return_value=fake_driver),
        patch("services.memgraph_service.close_driver") as fake_close,
    ):
        from services import memgraph_service

        result = memgraph_service._run_query("MATCH (n) RETURN n")

    assert result == [fake_record]
    fake_close.assert_not_called()
