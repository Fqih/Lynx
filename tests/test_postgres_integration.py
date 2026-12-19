"""Real-PostgreSQL checks. Skipped unless LYNX_TEST_PG_DSN is set.

docker run --rm -d -p 55432:5432 -e POSTGRES_PASSWORD=pw postgres:16-alpine
LYNX_TEST_PG_DSN=postgresql://postgres:pw@127.0.0.1:55432/postgres pytest tests/test_postgres_integration.py
"""

import os
from urllib.parse import urlparse

import pytest

DSN = os.getenv("LYNX_TEST_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="LYNX_TEST_PG_DSN not set")


@pytest.fixture()
def lynx_db(monkeypatch):
    import psycopg2

    from services import db_service

    u = urlparse(DSN)
    schema = "lynx_test"
    admin = psycopg2.connect(DSN)
    admin.autocommit = True
    admin.cursor().execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
    for k, v in {
        "POSTGRES_HOST": u.hostname,
        "POSTGRES_PORT": str(u.port or 5432),
        "POSTGRES_USER": u.username,
        "POSTGRES_PASSWORD": u.password or "",
        "POSTGRES_DB": u.path.lstrip("/"),
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(db_service, "DB_SCHEMA", schema)
    monkeypatch.setattr(db_service, "_connection_pool", None)
    yield db_service
    if db_service._connection_pool is not None:
        db_service._connection_pool.closeall()
    admin.cursor().execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
    admin.close()


def test_migrations_are_idempotent_and_stay_in_own_schema(lynx_db):
    from services.migrate import run_migrations

    assert run_migrations() == ["0001_init"]
    assert run_migrations() == []
    with lynx_db.get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = %s",
            ("lynx_test",),
        )
        tables = {r[0] for r in cur.fetchall()}
    assert {"transactions", "log_current", "reports", "ai_request_logs"} <= tables


def test_insert_and_read_back_and_history_sync(lynx_db, tmp_path):
    from services import source_sync
    from services.migrate import run_migrations

    run_migrations()
    log_id = lynx_db.insert_log({"user_id": 1, "merchant_name": "m", "amount_log": 2.0, "hour": 3})
    assert lynx_db.get_transaction(log_id)["merchant_name"] == "m"

    csv_path = tmp_path / "h.csv"
    csv_path.write_text("u,m,a,t,f\n1,m,10,2026-01-01 10:00:00,1\n1,m,20,2026-01-02 10:00:00,0\n")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"source:\n  csv: {csv_path}\n  columns:\n    user_id: u\n    merchant_name: m\n"
        "    amount: a\n    timestamp: t\n    is_fraud: f\n"
    )
    summary = source_sync.run_sync(cfg)
    assert summary["inserted"] == 2
    assert lynx_db.get_merchant_fraud_rate("m") == pytest.approx(0.5)
