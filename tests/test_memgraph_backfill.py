"""tests/test_memgraph_backfill.py — Memgraph auto-backfill from log_current.

`populate_from_postgres_if_empty()` runs at app boot. It must:
  - be a no-op when Memgraph already has nodes (don't wipe-and-rebuild every restart);
  - backfill when the graph is empty;
  - keep going when one row's insert fails (count == N-1 successes).
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch


from services import memgraph_service


class _FakeCursor:
    def __init__(self, fetchall_rows=None, fetchone_row=None):
        # Queue of fetchall() results. The backfill loop calls fetchall()
        # repeatedly until it returns []; we drain the queue then return [].
        self._fetchall_queue = [fetchall_rows] if fetchall_rows else [[]]
        self._fetchone = fetchone_row
        self.executed: list[str] = []

    def execute(self, sql, params=()):
        self.executed.append(sql)

    def fetchone(self):
        return self._fetchone

    def fetchall(self):
        if self._fetchall_queue:
            return self._fetchall_queue.pop(0)
        return []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeConn:
    def __init__(self, cur):
        self._c = cur

    def cursor(self):
        return self._c

    def commit(self):
        pass

    def rollback(self):
        pass


def _ctx(cur):
    @contextmanager
    def _c():
        try:
            yield _FakeConn(cur)
        finally:
            pass

    return _c


def test_skips_when_graph_has_nodes():
    """Existing nodes → no Postgres reads, return 0."""
    fake_run = patch.object(memgraph_service, "_run_query", return_value=[{"c": 5}]).start()
    try:
        n = memgraph_service.populate_from_postgres_if_empty()
        assert n == 0
        # Exactly one query (the MATCH count), no log_current reads.
        assert fake_run.call_count == 1
    finally:
        patch.stopall()


def test_backfills_when_empty():
    """Count returns 0 → reads log_current → calls UNWIND batch insert."""
    # First _run_query returns [{"c":0}] (list of dict); subsequent UNWIND calls
    # also need to return something truthy so the loop thinks the batch succeeded.
    with (
        patch.object(
            memgraph_service,
            "_run_query",
            side_effect=[
                [{"c": 0}],
                [{"written": 3}],
                [{"written": 3}],
                [{"written": 3}],
                [{"written": 3}],
            ],
        ) as fake_run,
        patch(
            "services.db_service.get_conn",
            _ctx(
                _FakeCursor(
                    fetchall_rows=[
                        (1, 100, "Amazon", 50.0, 14, "5411", False, None, None),
                        (2, 101, "Walmart", 30.0, 9, "5411", True, "FRAUD", None),
                        (3, 102, "Target", 20.0, 18, "5411", False, "NON-FRAUD", "approved"),
                    ]
                )
            ),
        ),
    ):
        n = memgraph_service.populate_from_postgres_if_empty()
    assert n == 3
    # First call is the MATCH count, second is the UNWIND batch insert.
    assert fake_run.call_count == 2
    # The UNWIND call must carry 3 user_ids (and 3 of every parallel array).
    unwind_call = fake_run.call_args_list[1]
    assert "UNWIND range(0, size($user_ids)-1)" in unwind_call.args[0]
    assert unwind_call.kwargs["user_ids"] == [100, 101, 102]
    assert unwind_call.kwargs["frauds"] == [False, True, False]


def test_handles_per_row_failures():
    """If the batch UNWIND raises, fall back to per-row insert_new_transaction;
    one row's failure doesn't kill the rest."""
    # _run_query is called: (1) count, (2) UNWIND batch — raises → per-row path
    with (
        patch.object(
            memgraph_service, "_run_query", side_effect=[[{"c": 0}], RuntimeError("batch boom")]
        ),
        patch.object(
            memgraph_service,
            "insert_new_transaction",
            side_effect=[True, RuntimeError("row boom"), True],
        ),
        patch(
            "services.db_service.get_conn",
            _ctx(
                _FakeCursor(
                    fetchall_rows=[
                        (1, 1, "M1", 1.0, 1, "x", False, None, None),
                        (2, 2, "M2", 2.0, 2, "x", False, None, None),
                        (3, 3, "M3", 3.0, 3, "x", False, None, None),
                    ]
                )
            ),
        ),
    ):
        n = memgraph_service.populate_from_postgres_if_empty()
    # First batch UNWIND raises → per-row path: row 1 ok, row 2 boom, row 3 ok → 2.
    assert n == 2


def test_returns_zero_when_log_current_empty():
    with (
        patch.object(memgraph_service, "_run_query", return_value=[{"c": 0}]),
        patch("services.db_service.get_conn", _ctx(_FakeCursor(fetchall_rows=[]))),
    ):
        n = memgraph_service.populate_from_postgres_if_empty()
    assert n == 0


def test_count_check_failure_is_non_fatal():
    """If MATCH (n) itself fails, return 0 instead of crashing boot."""
    with patch.object(memgraph_service, "_run_query", side_effect=RuntimeError("driver dead")):
        n = memgraph_service.populate_from_postgres_if_empty()
    assert n == 0


def test_backfill_passes_fraud_rate_to_memgraph():
    """Regression: prior to the fix, UNWIND created User/Merchant nodes
    without `fraud_rate` — every node landed at 0 — and the dashboard
    filter `WHERE fraud_rate > 0` hid the whole graph. The fix computes
    `user_fraud_rate` + `merchant_fraud_rate` per row from the `transactions`
    table and SETs them on the MERGE.

    This test verifies the UNWIND payload includes the per-row fraud_rate
    arrays AND the Cypher SETs them on the nodes.
    """
    with (
        patch.object(
            memgraph_service,
            "_run_query",
            side_effect=[[{"c": 0}], [{"written": 2}], [{"written": 2}]],
        ) as fake_run,
        patch(
            "services.db_service.batch_fraud_rates_for_users", return_value={100: 0.10, 101: 0.50}
        ),
        patch(
            "services.db_service.batch_fraud_rates_for_merchants",
            return_value={"Amazon": 0.25, "Walmart": 0.75},
        ),
        patch(
            "services.db_service.get_conn",
            _ctx(
                _FakeCursor(
                    fetchall_rows=[
                        (1, 100, "Amazon", 50.0, 14, "5411", False, "FRAUD", None),
                        (2, 101, "Walmart", 30.0, 9, "5411", True, "NON-FRAUD", "approved"),
                    ]
                )
            ),
        ),
    ):
        n = memgraph_service.populate_from_postgres_if_empty()
    assert n == 2

    # Find the UNWIND call (2nd call_args — first is the MATCH count)
    unwind_call = fake_run.call_args_list[1]
    cypher = unwind_call.args[0]
    kw = unwind_call.kwargs

    # The Cypher must SET fraud_rate on both node types — otherwise the
    # backfill goes back to the silent fraud_rate=0 bug.
    assert "SET u.fraud_rate = user_fr" in cypher, (
        "UNWIND MERGE must SET u.fraud_rate on CREATE/MATCH — "
        "without this, every user node shows fraud_rate=0 and the dashboard filter "
        "WHERE fraud_rate > 0 hides them all."
    )
    assert "SET m.fraud_rate = merch_fr" in cypher, (
        "UNWIND MERGE must SET m.fraud_rate on CREATE/MATCH"
    )

    # The per-row arrays must be passed in and aligned with user_ids/merch_names
    assert kw["user_frs"] == [0.10, 0.50]
    assert kw["merch_frs"] == [0.25, 0.75]
    assert len(kw["user_frs"]) == len(kw["user_ids"])
    assert len(kw["merch_frs"]) == len(kw["merch_names"])


def test_backfill_fraud_rate_falls_back_to_zero_on_unknown_user():
    """If a user_id/merchant_name has no history in `transactions`, the
    fraud_rate is 0.0 (the dashboard filter `WHERE fraud_rate > 0` will
    hide that node, but that's the right default — no data ≠ safe)."""
    with (
        patch.object(
            memgraph_service,
            "_run_query",
            side_effect=[[{"c": 0}], [{"written": 1}], [{"written": 1}]],
        ) as fake_run,
        patch("services.db_service.batch_fraud_rates_for_users", return_value={}),
        patch("services.db_service.batch_fraud_rates_for_merchants", return_value={"Amazon": 0.30}),
        patch(
            "services.db_service.get_conn",
            _ctx(
                _FakeCursor(
                    fetchall_rows=[
                        (1, 999, "Amazon", 50.0, 14, "5411", False, None, None),
                    ]
                )
            ),
        ),
    ):
        n = memgraph_service.populate_from_postgres_if_empty()
    assert n == 1
    unwind_call = fake_run.call_args_list[1]
    assert unwind_call.kwargs["user_frs"] == [0.0]
    assert unwind_call.kwargs["merch_frs"] == [0.30]
