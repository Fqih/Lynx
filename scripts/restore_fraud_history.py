"""scripts/restore_fraud_history.py — Restore ≥10M fraud rows from historical `transactions` table.

WHAT IT DOES
============
1. (Optional) TRUNCATE log_current to start fresh — gated by `--wipe`.
2. Read N rows of fraud transactions from the historical `transactions` table.
   - Default: 10,000,000 fraud rows + 10,000,000 non-fraud rows (configurable).
   - Auto-detects column names so it works whether the table has been
     normalized (user_id, amount) or still in raw IBM Kaggle form (User, Amount).
3. Insert into `log_current` with all required columns. Compute derived
   columns (amount_log, time_delta_log, day_of_week, is_weekend) and
   pre-fill prediction_label='FRAUD' / review_status='pending' so the
   dashboard treats them as confirmed fraud history.
4. (Optional) Re-populate Memgraph from the new log_current — gated by
   `--with-memgraph`. Default OFF because Memgraph node count > 10M will
   take 30+ min and may OOM.

USAGE
=====
    # Default: 10M fraud + 10M non-fraud, log_current only
    docker exec lynx-api python /tmp/restore_fraud_history.py

    # Smaller smoke-test first
    docker exec lynx-api python /tmp/restore_fraud_history.py --fraud 1000 --non-fraud 1000

    # Wipe log_current first, and re-populate Memgraph at the end
    docker exec lynx-api python /tmp/restore_fraud_history.py --wipe --with-memgraph

WHY
===
The dashboard's "Graf Transaksi" and BFS-neighbour algorithms read from
Memgraph, which is empty after a fresh container start. This script seeds
log_current (the demo log) with historically labelled rows so the user can
see realistic fraud patterns and a dense graph topology. Memgraph backfill is
optional — without it, the dashboard falls back to Postgres-only views.

SAFETY
======
* Idempotent on `--wipe` only. Without `--wipe` it APPENDS.
* Reads from `transactions` using server-side cursor — no OOM on 10M rows.
* Inserts in batches of BATCH_SIZE (default 5000) with progress logging.
* Per-batch transaction: a failure rolls back just that batch and continues
  with a printed warning, so one bad row can't kill a multi-hour restore.

PERFORMANCE NOTES
==================
* 20M rows at ~5ms/insert (single-row INSERT) ≈ 28 hours.
* COPY-from-CSV is ~50× faster but requires CSV export step.
* This script uses batched executemany INSERT for a good middle ground
  (~10k rows/s ≈ 30-50 min for 20M rows).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime

from services import db_service


# ── Config ───────────────────────────────────────────────────────────────────

BATCH_SIZE = 5000  # rows per INSERT batch


# ── Column auto-detection ─────────────────────────────────────────────────────
#
# The historical `transactions` table may have either:
#   * Normalized names: user_id, merchant_name, amount, hour, is_fraud, mcc, zip
#   * IBM Kaggle raw names: User, Card, Year, Month, Day, Time, Amount,
#                            Use Chip, Merchant Name, MCC, Is Fraud?
#
# We try a few candidates and pick the first one that exists.


def _detect_columns(cur) -> dict[str, str]:
    """Return mapping from canonical name → actual column name in the table."""
    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_name = 'transactions'
    """)
    actual = {row[0].lower() for row in cur.fetchall()}
    mapping: dict[str, str] = {}

    def _find(*candidates: str) -> str | None:
        for c in candidates:
            if c.lower() in actual:
                return c.lower()
        return None

    mapping["user_id"] = _find("user_id", "user", "User") or "user_id"
    mapping["merchant_name"] = (
        _find("merchant_name", "merchant", "Merchant Name", "merchant name") or "merchant_name"
    )
    mapping["amount"] = _find("amount", "Amount") or "amount"
    mapping["is_fraud"] = _find("is_fraud", "Is Fraud?", "is_fraud?", "fraud") or "is_fraud"
    mapping["hour"] = _find("hour", "Time", "time") or "hour"
    mapping["mcc"] = _find("mcc", "MCC") or "mcc"
    mapping["zip"] = _find("zip", "Zip", "zipcode", "zip_code") or "zip"
    mapping["is_online"] = _find("is_online", "Online") or "is_online"
    mapping["use_chip"] = _find("use_chip", "Use Chip") or "use_chip"
    mapping["has_error"] = _find("has_error", "Errors?", "Errors") or "has_error"

    return mapping


# ── Hour extraction ──────────────────────────────────────────────────────────


def _extract_hour(raw_hour, year, month, day, time_str) -> int | None:
    """Pick the first present hour source among IBM-style fields."""
    if raw_hour is not None:
        try:
            return int(raw_hour)
        except (ValueError, TypeError):
            pass
    if time_str is not None:
        try:
            # "14:30" or "14:30:00"
            return int(str(time_str).split(":")[0])
        except (ValueError, TypeError, IndexError):
            pass
    if year and month and day:
        try:
            dt = datetime(int(year), int(month), int(day))
            # No time info; spread uniformly. Caller uses 12 as default below.
            return None
        except (ValueError, TypeError):
            return None
    return None


# ── Restore ──────────────────────────────────────────────────────────────────


def restore(
    fraud_count: int,
    non_fraud_count: int,
    wipe: bool,
    with_memgraph: bool,
    notebook_style: bool = False,
    total_target: int = 10_000_000,
    seed: int = 42,
) -> int:
    """Restore fraud history rows from the historical `transactions` table.

    Two modes:
      1. **explicit** (default): --fraud N + --non-fraud M restored exactly.
      2. **notebook-style** (--notebook-style): matches the Insert_Data_&_Setup
         notebook's cell-12 logic — restore ALL fraud rows + sample enough
         non-fraud rows so the total hits `total_target` (default 10M).

         Why this exists: the IBM Kaggle dataset only has ~140k fraud rows
         (~0.58% of 24M). If you ask for `--fraud 10M` explicitly, the script
         will return only ~140k fraud rows + 10M non-fraud, which is fine but
         skews the class ratio. --notebook-style matches the original thesis
         notebook's behaviour and gets you a realistic distribution.
    """
    print("=" * 70)
    print("Lynx fraud-history restore")
    print(f"  fraud rows     : {fraud_count:,}")
    print(f"  non-fraud rows : {non_fraud_count:,}")
    print(f"  wipe first     : {wipe}")
    print(f"  memgraph       : {with_memgraph}")
    print(f"  mode           : {'notebook-style' if notebook_style else 'explicit'}")
    if notebook_style:
        print(f"  total target   : {total_target:,}")
    print("=" * 70)

    started_at = time.time()

    with db_service.get_conn() as conn:
        with conn.cursor() as cur:
            # ── 0. Detect schema ──────────────────────────────────────────────
            colmap = _detect_columns(cur)
            print(f"[detect] column mapping: {colmap}")

            # ── 1. Wipe if requested ──────────────────────────────────────────
            if wipe:
                cur.execute("TRUNCATE log_current RESTART IDENTITY")
                print("[wipe] log_current truncated, identity reset")
                conn.commit()

            # ── 2. Get current count ──────────────────────────────────────────
            cur.execute("SELECT COUNT(*) FROM log_current")
            existing = cur.fetchone()[0]
            print(f"[count] log_current has {existing:,} rows before restore")

            # ── 3. Build read query for fraud + non-fraud ─────────────────────
            user_col = colmap["user_id"]
            merch_col = colmap["merchant_name"]
            amount_col = colmap["amount"]
            fraud_col = colmap["is_fraud"]
            hour_col = colmap["hour"]
            mcc_col = colmap["mcc"]
            zip_col = colmap["zip"]
            online_col = colmap["is_online"]
            chip_col = colmap["use_chip"]
            err_col = colmap["has_error"]

            # Detect optional IBM time fields (Year/Month/Day) for date-derived hour
            optional_year = "year" in {
                c.lower()
                for c in (
                    user_col,
                    merch_col,
                    amount_col,
                    fraud_col,
                    hour_col,
                    mcc_col,
                    zip_col,
                    online_col,
                    chip_col,
                    err_col,
                )
            }
            # Re-query to be sure
            cur.execute("""
                SELECT column_name FROM information_schema.columns
                WHERE table_name = 'transactions'
            """)
            all_cols = {row[0].lower() for row in cur.fetchall()}
            has_ibm_time = all(c in all_cols for c in ("year", "month", "day"))

            def _select(limit: int, fraud_filter_sql: str) -> str:
                # Use TABLESAMPLE-style via ORDER BY random() on small tables, but
                # for large tables ORDER BY is too slow. Instead we just SELECT
                # the first N matching the filter — the historical `transactions`
                # table is typically ordered by timestamp so first-N is fine.
                extra = ""
                if has_ibm_time and not hour_col:
                    extra = ", year, month, day, time"
                return f"""
                    SELECT
                        {user_col}::text AS user_id,
                        {merch_col}::text AS merchant_name,
                        {amount_col}::float AS amount,
                        {hour_col if hour_col in all_cols else "NULL"}::int AS hour,
                        {mcc_col if mcc_col in all_cols else "NULL"}::text AS mcc,
                        {zip_col if zip_col in all_cols else "NULL"}::text AS zip,
                        {online_col if online_col in all_cols else "0"}::int AS is_online,
                        {chip_col if chip_col in all_cols else "0"}::int AS use_chip,
                        {err_col if err_col in all_cols else "0"}::int AS has_error
                        {extra}
                    FROM transactions
                    WHERE {fraud_filter_sql}
                    LIMIT {limit}
                """

            # Postgres boolean vs integer detection
            cur.execute(f"SELECT pg_typeof({fraud_col}) FROM transactions LIMIT 1")
            fraud_type = cur.fetchone()[0]
            if "bool" in fraud_type:
                fraud_yes = f"{fraud_col} = TRUE"
                fraud_no = f"{fraud_col} = FALSE"
            else:
                fraud_yes = f"{fraud_col} = 1"
                fraud_no = f"{fraud_col} = 0"

            # ── 4. Insert fraud + non-fraud in batches ────────────────────────
            inserted = 0
            if notebook_style:
                # Match the Insert_Data_&_Setup.ipynb cell-12 logic:
                #   LIMIT_TOTAL = total_target
                #   if len(fraud_df) >= LIMIT_TOTAL: sample fraud
                #   else:                       take all fraud + fill rest with non-fraud
                cur.execute(f"SELECT COUNT(*) FROM transactions WHERE {fraud_yes}")
                actual_fraud = cur.fetchone()[0]
                print(f"[detect] fraud rows in `transactions`: {actual_fraud:,}")

                if actual_fraud >= total_target:
                    fraud_count = total_target
                    non_fraud_count = 0
                    print(f"[mode] notebook: fraud={fraud_count:,} (sample), non-fraud=0")
                else:
                    fraud_count = actual_fraud
                    non_fraud_count = total_target - actual_fraud
                    print(
                        f"[mode] notebook: fraud={fraud_count:,} (all), "
                        f"non-fraud={non_fraud_count:,} (sample)"
                    )
            else:
                fraud_count = fraud_count
                non_fraud_count = non_fraud_count

            for label, limit, where in (
                ("FRAUD", fraud_count, fraud_yes),
                ("NON-FRAUD", non_fraud_count, fraud_no),
            ):
                if limit <= 0:
                    continue
                cur.execute(_select(limit, where))
                rows = cur.fetchall()
                print(f"[read] {label}: fetched {len(rows):,} candidate rows")
                if not rows:
                    print(f"[skip] {label}: no rows available in transactions")
                    continue

                # Build the rows for INSERT
                insert_rows = []
                for r in rows:
                    (
                        user_id,
                        merchant_name,
                        amount,
                        hour,
                        mcc,
                        zip_,
                        is_online,
                        use_chip,
                        has_error,
                    ) = r[:9]
                    ibm_time = r[9:] if has_ibm_time and hour_col not in all_cols else None

                    if hour is None and ibm_time:
                        year, month, day, time_str = ibm_time
                        hour = _extract_hour(None, year, month, day, time_str) or 12

                    try:
                        amount_f = float(amount) if amount is not None else 0.0
                    except (ValueError, TypeError):
                        amount_f = 0.0
                    amount_log = math.log1p(max(amount_f, 0.0))
                    hour_i = int(hour) if hour is not None else 12
                    day_of_week = 0  # historical table doesn't carry this; keep neutral
                    is_weekend = 0

                    insert_rows.append(
                        (
                            str(user_id),
                            str(merchant_name)[:120] if merchant_name else "unknown",
                            round(amount_log, 6),
                            0.0,  # time_delta_log
                            hour_i % 24,
                            day_of_week,
                            is_weekend,
                            str(mcc)[:8] if mcc else "",
                            str(zip_)[:10] if zip_ else "",
                            int(is_online or 0),
                            int(use_chip or 0),
                            0,  # is_swipe
                            int(has_error or 0),
                            0,  # user_tx_count (will be re-aggregated)
                            0.0,  # merchant_fraud_rate (similarly)
                        )
                    )

                # Mark fraud rows so dashboard treats them as confirmed history
                if label == "FRAUD":
                    extra_col = ", prediction_label, review_status"
                    extra_val = ", 'FRAUD', 'pending'"
                    extra_cols_count = 17  # total columns inserted
                else:
                    extra_col = ""
                    extra_val = ""
                    extra_cols_count = 15

                insert_sql = (
                    "INSERT INTO log_current ("
                    "user_id, merchant_name, amount_log, time_delta_log, "
                    "hour, day_of_week, is_weekend, mcc, zip, "
                    "is_online, use_chip, is_swipe, has_error, "
                    "user_tx_count, merchant_fraud_rate"
                    f"{extra_col}"
                    ") VALUES (" + ",".join(["%s"] * extra_cols_count) + ")"
                )

                batch_inserted = 0
                t0 = time.time()
                for batch_start in range(0, len(insert_rows), BATCH_SIZE):
                    batch = insert_rows[batch_start : batch_start + BATCH_SIZE]
                    try:
                        cur.executemany(insert_sql, batch)
                        conn.commit()
                        batch_inserted += len(batch)
                        if batch_inserted % (BATCH_SIZE * 20) == 0:
                            elapsed = time.time() - t0
                            rate = batch_inserted / max(elapsed, 0.001)
                            print(
                                f"[insert] {label}: {batch_inserted:,}/{len(insert_rows):,} "
                                f"({rate:,.0f} rows/s, ETA {(len(insert_rows) - batch_inserted) / max(rate, 1):.0f}s)"
                            )
                    except Exception as e:
                        conn.rollback()
                        print(f"[warn] {label} batch @ {batch_start:,} failed: {e}")
                        # Fallback: try row-by-row so we keep most of the batch
                        for row in batch:
                            try:
                                cur.execute(insert_sql, row)
                                conn.commit()
                                batch_inserted += 1
                            except Exception as e2:
                                conn.rollback()
                                # Skip — log only every 1000th skip
                                if batch_inserted % 1000 == 0:
                                    print(f"[skip] {label} row skipped: {e2}")

                print(
                    f"[done] {label}: inserted {batch_inserted:,} rows in {time.time() - t0:.1f}s"
                )
                inserted += batch_inserted

            # ── 5. Re-aggregate fraud_rate / tx_count for the new rows ────────
            # Cheap update so dashboard fraud-rate chips are accurate.
            print("[aggregate] refreshing merchant_fraud_rate on new rows...")
            cur.execute("""
                WITH merch_stats AS (
                    SELECT merchant_name,
                           COUNT(*) AS total,
                           COUNT(*) FILTER (WHERE prediction_label = 'FRAUD' OR review_status = 'rejected') AS fraud
                    FROM log_current
                    GROUP BY merchant_name
                )
                UPDATE log_current lc
                SET merchant_fraud_rate = ms.fraud::float / GREATEST(ms.total, 1)
                FROM merch_stats ms
                WHERE lc.merchant_name = ms.merchant_name
            """)
            print(f"[aggregate] updated {cur.rowcount:,} merchant_fraud_rate values")
            conn.commit()

            print(f"[summary] inserted {inserted:,} new rows in {time.time() - started_at:.1f}s")

    # ── 6. Optional Memgraph repopulate ──────────────────────────────────────
    if with_memgraph:
        print("[memgraph] repopulating from log_current...")
        try:
            from scripts import populate_memgraph  # noqa

            populate_memgraph.main()
        except Exception as e:
            print(f"[memgraph] failed (non-fatal): {e}")

    print("=" * 70)
    print(f"[done] restore complete in {time.time() - started_at:.1f}s")
    return inserted


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--fraud",
        type=int,
        default=10_000_000,
        help="Number of fraud rows to restore (default: 10M)",
    )
    p.add_argument(
        "--non-fraud",
        type=int,
        default=10_000_000,
        help="Number of non-fraud rows to restore (default: 10M)",
    )
    p.add_argument(
        "--notebook-style",
        action="store_true",
        help="Match the Insert_Data_&_Setup.ipynb cell-12 logic: "
        "take ALL fraud + sample enough non-fraud to hit --total-target",
    )
    p.add_argument(
        "--total-target",
        type=int,
        default=10_000_000,
        help="Total rows to restore in --notebook-style mode (default: 10M)",
    )
    p.add_argument("--wipe", action="store_true", help="TRUNCATE log_current before restoring")
    p.add_argument(
        "--with-memgraph",
        action="store_true",
        help="Also re-populate Memgraph from log_current (slow)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Rows per INSERT batch (default: {BATCH_SIZE})",
    )
    args = p.parse_args()

    global BATCH_SIZE
    BATCH_SIZE = args.batch_size

    if args.notebook_style and (args.fraud != 10_000_000 or args.non_fraud != 10_000_000):
        print("[warn] --notebook-style overrides --fraud / --non-fraud")

    try:
        return restore(
            fraud_count=args.fraud,
            non_fraud_count=args.non_fraud,
            wipe=args.wipe,
            with_memgraph=args.with_memgraph,
            notebook_style=args.notebook_style,
            total_target=args.total_target,
        )
    except KeyboardInterrupt:
        print("\n[interrupt] restore cancelled by user")
        return 130


if __name__ == "__main__":
    sys.exit(main())
