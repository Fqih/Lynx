"""Tests for services/source_sync.py — mapping a user's data onto Lynx fields."""

import csv
from datetime import datetime

import pytest

from services import source_sync as ss


def test_normalize_row_derives_fields():
    row = ss.normalize_row(
        {
            "user_id": "42",
            "merchant_name": "Toko A",
            "amount": "99.0",
            "timestamp": "2026-03-07T23:15:00",  # Saturday
            "is_fraud": "true",
        }
    )
    assert row["user_id"] == 42
    assert row["hour"] == 23
    assert row["is_weekend"] == 1
    assert row["is_fraud"] == 1
    assert row["amount_log"] == pytest.approx(4.6051701, rel=1e-6)


def test_non_numeric_user_id_is_hashed_stably():
    a = ss.normalize_row(
        {"user_id": "a@b.com", "merchant_name": "m", "amount": 1, "timestamp": "2026-01-01"}
    )
    b = ss.normalize_row(
        {"user_id": "a@b.com", "merchant_name": "m", "amount": 1, "timestamp": "2026-01-01"}
    )
    assert a["user_id"] == b["user_id"]
    assert 0 <= a["user_id"] < 2**63


def test_non_numeric_user_id_rejected_when_hash_disabled():
    with pytest.raises(ss.MappingError):
        ss.normalize_row(
            {"user_id": "x", "merchant_name": "m", "amount": 1, "timestamp": "2026-01-01"},
            {"hash_non_numeric_user_id": False},
        )


def test_missing_required_field():
    with pytest.raises(ss.MappingError, match="merchant_name"):
        ss.normalize_row({"user_id": 1, "amount": 1, "timestamp": "2026-01-01"})


def test_amount_scale_and_custom_fraud_values():
    row = ss.normalize_row(
        {
            "user_id": 1,
            "merchant_name": "m",
            "amount": 10,
            "timestamp": datetime(2026, 1, 1),
            "is_fraud": "CB",
        },
        {"amount_scale": 0.5, "fraud_values": ["CB"]},
    )
    assert row["amount"] == 5.0
    assert row["is_fraud"] == 1


def test_load_config_requires_source_kind(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("source: {}\n")
    with pytest.raises(ss.MappingError):
        ss.load_config(p)


def test_table_mode_rejects_injection():
    with pytest.raises(ss.MappingError):
        ss._build_select({"table": "t; DROP TABLE x", "columns": {"user_id": "a"}})
    with pytest.raises(ss.MappingError):
        ss._build_select({"table": "t", "columns": {"user_id": 'a"; --'}})


def test_csv_source_and_dry_run(tmp_path):
    csv_path = tmp_path / "tx.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cust", "shop", "amt", "ts", "chargeback"])
        w.writerow(["7", "Kopi", "12.5", "2026-02-01 10:00:00", "0"])
        w.writerow(["8", "Gadget", "900", "2026-02-02 03:00:00", "1"])
        w.writerow(["9", "", "5", "2026-02-02 03:00:00", "0"])  # missing merchant
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"source:\n  csv: {csv_path}\n  columns:\n    user_id: cust\n    merchant_name: shop\n"
        "    amount: amt\n    timestamp: ts\n    is_fraud: chargeback\n"
    )
    summary = ss.run_sync(cfg, dry_run=True)
    assert summary["read"] == 3
    assert summary["valid"] == 2
    assert summary["skipped"] == 1
    assert summary["fraud_rows"] == 1
    assert summary["inserted"] == 0
