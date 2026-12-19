"""services/source_sync.py — Import labelled history from the user's own system.

Reads from a read-only source (PostgreSQL query/table or CSV) described by a
YAML mapping and writes normalized rows into Lynx's own `transactions` table.
The source database is never modified.
"""

import csv
import hashlib
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

import yaml

REQUIRED = ("user_id", "merchant_name", "amount", "timestamp")
OPTIONAL = ("is_fraud", "mcc", "zip", "is_online", "use_chip", "has_error")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$")

DEFAULT_FRAUD_VALUES = [1, "1", True, "true", "TRUE", "yes", "Yes", "fraud", "FRAUD"]


class MappingError(ValueError):
    """The source config or a source row cannot be mapped to Lynx fields."""


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    src = cfg.get("source")
    if not isinstance(src, dict):
        raise MappingError("config needs a top-level `source:` section")
    if not any(k in src for k in ("query", "table", "csv")):
        raise MappingError("source needs one of: query, table, csv")
    if "table" in src or "csv" in src:
        cols = src.get("columns") or {}
        missing = [f for f in REQUIRED if f not in cols]
        if missing and "query" not in src:
            raise MappingError(f"source.columns is missing required fields: {missing}")
    return cfg


def _to_int(value, default=0) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, str):
        return 1 if value.strip().lower() in {"1", "true", "yes", "y", "t"} else 0
    return int(bool(value))


def _to_float(value):
    if value is None or value == "":
        return None
    return float(value)


def _parse_ts(value) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.utcfromtimestamp(value)
    s = str(value).strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except ValueError as exc:
        raise MappingError(f"unparseable timestamp: {value!r}") from exc


def hash_user_id(value) -> int:
    """Stable 63-bit integer for ids that are not already integers."""
    digest = hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFFFFFFFFFF


def normalize_row(raw: dict, options: dict | None = None) -> dict:
    """Turn a row keyed by Lynx field names into a `transactions` insert dict."""
    opts = options or {}
    for field in REQUIRED:
        if raw.get(field) in (None, ""):
            raise MappingError(f"missing required field {field!r}")

    uid = raw["user_id"]
    try:
        user_id = int(uid)
    except (TypeError, ValueError):
        if not opts.get("hash_non_numeric_user_id", True):
            raise MappingError(f"user_id {uid!r} is not an integer") from None
        user_id = hash_user_id(uid)

    amount = float(raw["amount"]) * float(opts.get("amount_scale", 1.0))
    ts = _parse_ts(raw["timestamp"])
    fraud_values = opts.get("fraud_values", DEFAULT_FRAUD_VALUES)
    is_fraud = 1 if raw.get("is_fraud") in fraud_values else 0

    return {
        "user_id": user_id,
        "merchant_name": str(raw["merchant_name"]),
        "amount": amount,
        "amount_log": math.log1p(max(amount, 0.0)),
        "timestamp": ts,
        "hour": ts.hour,
        "day_of_week": ts.weekday(),
        "is_weekend": 1 if ts.weekday() >= 5 else 0,
        "mcc": _to_float(raw.get("mcc")),
        "zip": _to_float(raw.get("zip")),
        "is_online": _to_int(raw.get("is_online")),
        "use_chip": _to_int(raw.get("use_chip")),
        "has_error": _to_int(raw.get("has_error")),
        "is_fraud": is_fraud,
    }


def _build_select(src: dict) -> str:
    table = src["table"]
    if not _IDENT.match(table):
        raise MappingError(f"invalid table name: {table!r}")
    parts = []
    for field, col in (src.get("columns") or {}).items():
        if field not in REQUIRED + OPTIONAL:
            raise MappingError(f"unknown Lynx field in columns: {field!r}")
        if not _IDENT.match(str(col)):
            raise MappingError(f"invalid column name: {col!r}")
        parts.append(f'"{col}" AS "{field}"')
    return f"SELECT {', '.join(parts)} FROM {table}"


def iter_source_rows(cfg: dict, since: str | None = None) -> Iterator[dict]:
    """Yield raw rows keyed by Lynx field names from the configured source."""
    src = cfg["source"]
    if "csv" in src:
        cols = src.get("columns") or {}
        with open(src["csv"], newline="", encoding="utf-8") as fh:
            for rec in csv.DictReader(fh):
                yield {field: rec.get(col) for field, col in cols.items()}
        return

    import psycopg2
    import psycopg2.extras

    dsn = os.environ.get(src.get("dsn_env", "SOURCE_DATABASE_URL"))
    if not dsn:
        raise MappingError(f"env var {src.get('dsn_env', 'SOURCE_DATABASE_URL')} is not set")
    sql = src.get("query") or _build_select(src)
    conn = psycopg2.connect(dsn, options="-c default_transaction_read_only=on")
    try:
        with conn.cursor(name="lynx_source", cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.itersize = 5000
            cur.execute(sql, {"since": since or "1970-01-01"})
            for rec in cur:
                yield dict(rec)
    finally:
        conn.close()


_INSERT_COLS = (
    "user_id",
    "merchant_name",
    "amount",
    "amount_log",
    "timestamp",
    "hour",
    "day_of_week",
    "is_weekend",
    "mcc",
    "zip",
    "is_online",
    "use_chip",
    "has_error",
    "is_fraud",
)


def insert_history(rows: Iterable[dict], batch_size: int = 5000) -> int:
    """Insert normalized rows into Lynx's `transactions` table. Returns row count."""
    from psycopg2.extras import execute_values

    from services import db_service

    sql = f"INSERT INTO transactions ({', '.join(chr(34) + c + chr(34) for c in _INSERT_COLS)}) VALUES %s"
    total = 0
    batch: list[tuple] = []

    def flush():
        nonlocal total, batch
        if not batch:
            return
        with db_service.get_conn() as conn, conn.cursor() as cur:
            execute_values(cur, sql, batch)
        total += len(batch)
        batch = []

    for row in rows:
        batch.append(tuple(row[c] for c in _INSERT_COLS))
        if len(batch) >= batch_size:
            flush()
    flush()
    return total


def run_sync(
    config_path: str | Path,
    *,
    since: str | None = None,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict:
    """Read, normalize, and (unless dry_run) store history. Returns a summary."""
    cfg = load_config(config_path)
    opts = cfg.get("options") or {}
    good: list[dict] = []
    skipped = 0
    errors: list[str] = []
    for i, raw in enumerate(iter_source_rows(cfg, since)):
        if limit is not None and i >= limit:
            break
        try:
            good.append(normalize_row(raw, opts))
        except MappingError as exc:
            skipped += 1
            if len(errors) < 5:
                errors.append(f"row {i}: {exc}")
    inserted = 0 if dry_run else insert_history(good)
    return {
        "read": len(good) + skipped,
        "valid": len(good),
        "skipped": skipped,
        "inserted": inserted,
        "fraud_rows": sum(r["is_fraud"] for r in good),
        "sample_errors": errors,
        "dry_run": dry_run,
    }
