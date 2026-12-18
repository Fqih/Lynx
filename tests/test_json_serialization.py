"""tests/test_json_serialization.py — _jsonable() helper for JSONB insert.

Bug repro: `update_analysis` was passing raw dicts to psycopg2.extras.Json,
which uses stdlib json.dumps — that raises TypeError on datetime, Decimal,
set, etc. Fix: walk the structure and convert unsupported leaves.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from services.db_service import _jsonable


def test_primitives_pass_through():
    assert _jsonable(None) is None
    assert _jsonable(True) is True
    assert _jsonable(42) == 42
    assert _jsonable(3.14) == 3.14
    assert _jsonable("hello") == "hello"


def test_datetime_to_iso():
    now = dt.datetime(2026, 7, 30, 14, 30, 0)
    assert _jsonable(now) == "2026-07-30T14:30:00"


def test_date_to_iso():
    d = dt.date(2026, 7, 30)
    assert _jsonable(d) == "2026-07-30"


def test_decimal_to_float():
    assert _jsonable(Decimal("12.34")) == 12.34


def test_set_to_list():
    s = {"a", "b", "c"}
    out = _jsonable(s)
    assert isinstance(out, list)
    assert sorted(out) == ["a", "b", "c"]


def test_dict_walks_recursively():
    payload = {
        "ts": dt.datetime(2026, 1, 1, 12, 0),
        "items": [dt.date(2026, 1, 2), Decimal("1.5")],
        "nested": {"deep": dt.datetime(2026, 1, 3)},
    }
    out = _jsonable(payload)
    assert out["ts"] == "2026-01-01T12:00:00"
    assert out["items"] == ["2026-01-02", 1.5]
    assert out["nested"]["deep"] == "2026-01-03T00:00:00"


def test_unknown_class_falls_back_to_str():
    class Custom:
        def __str__(self):
            return "custom-thing"

    assert _jsonable(Custom()) == "custom-thing"


def test_jsonable_output_is_json_dumps_safe():
    """Whatever _jsonable returns must round-trip through json.dumps."""
    import json

    payload = {
        "ts": dt.datetime(2026, 1, 1),
        "amount": Decimal("9.99"),
        "tags": {"x", "y"},
    }
    # This must not raise.
    json.dumps(_jsonable(payload))
