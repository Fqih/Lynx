"""services/migrate.py — Apply schema/migrations/*.sql inside Lynx's own schema.

Lynx only ever writes to the schema named by LYNX_DB_SCHEMA (default
"lynx"), so it can share a database with an existing system without
touching that system's tables. Set LYNX_DB_SCHEMA=public to adopt tables
that already live in `public`.
"""

from pathlib import Path

from services import db_service

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "schema" / "migrations"


def run_migrations() -> list[str]:
    """Apply pending migrations in filename order. Returns the versions applied."""
    applied: list[str] = []
    with db_service.get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{db_service.DB_SCHEMA}"')
            cur.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
            )
            cur.execute("SELECT version FROM schema_migrations")
            done = {r[0] for r in cur.fetchall()}
            for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
                if path.stem in done:
                    continue
                cur.execute(path.read_text(encoding="utf-8"))
                cur.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.stem,))
                applied.append(path.stem)
    return applied
