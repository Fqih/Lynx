"""Fill a fresh Lynx database with synthetic demo data.

    python -m scripts.seed_demo --history 5000 --live 40

History goes to `transactions` (labelled, ~3% fraud). Live rows go to
`log_current` so the dashboard has something to show. All data is random.
"""

import argparse
import random
from datetime import datetime, timedelta

from services import db_service, source_sync
from services.migrate import run_migrations

MERCHANTS = [
    "Kopi Senja",
    "Toko Gadget Prima",
    "Warung Bu Tini",
    "Travel Nusantara",
    "Fashion Hub",
    "Apotek Sehat",
    "Elektronik Jaya",
    "Bensin Sejahtera",
    "Game Top-Up Store",
    "Crypto Exchange X",
]
RISKY = {"Game Top-Up Store", "Crypto Exchange X", "Toko Gadget Prima"}


def _row(rng: random.Random, now: datetime, n_users: int) -> dict:
    merchant = rng.choice(MERCHANTS)
    risky = merchant in RISKY
    ts = now - timedelta(minutes=rng.randint(0, 60 * 24 * 90))
    night = rng.random() < (0.5 if risky else 0.1)
    ts = ts.replace(hour=rng.randint(0, 4) if night else rng.randint(8, 21))
    amount = rng.lognormvariate(5.5 if risky else 3.5, 0.9)
    p_fraud = 0.12 if risky and night else 0.01
    return {
        "user_id": rng.randint(1, n_users),
        "merchant_name": merchant,
        "amount": round(amount, 2),
        "timestamp": ts,
        "mcc": float(rng.choice([5411, 5812, 5999, 4511, 6051])),
        "is_online": int(risky or rng.random() < 0.3),
        "use_chip": int(rng.random() < 0.6),
        "has_error": int(rng.random() < 0.02),
        "is_fraud": int(rng.random() < p_fraud),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history", type=int, default=5000)
    ap.add_argument("--live", type=int, default=40)
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    now = datetime.utcnow()
    run_migrations()

    rows = [source_sync.normalize_row(_row(rng, now, args.users)) for _ in range(args.history)]
    print(f"history: inserted {source_sync.insert_history(rows)} rows into transactions")

    for _ in range(args.live):
        r = source_sync.normalize_row(_row(rng, now, args.users))
        db_service.insert_log(
            {
                "user_id": r["user_id"],
                "merchant_name": r["merchant_name"],
                "amount_log": r["amount_log"],
                "hour": r["hour"],
                "day_of_week": r["day_of_week"],
                "is_weekend": r["is_weekend"],
                "mcc": r["mcc"],
                "is_online": r["is_online"],
                "use_chip": r["use_chip"],
                "has_error": r["has_error"],
            }
        )
    print(f"live: inserted {args.live} rows into log_current")


if __name__ == "__main__":
    main()
