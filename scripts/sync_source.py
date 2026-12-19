"""Import labelled history from your own system into Lynx.

python -m scripts.sync_source --config config/source.yaml --dry-run
python -m scripts.sync_source --config config/source.yaml --since 2026-01-01
"""

import argparse
import json
import sys

from services import source_sync


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--since", help="only rows from this date (used as %%(since)s in your query)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true", help="validate the mapping, write nothing")
    args = ap.parse_args()
    try:
        summary = source_sync.run_sync(
            args.config, since=args.since, limit=args.limit, dry_run=args.dry_run
        )
    except source_sync.MappingError as exc:
        print(f"mapping error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0 if summary["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
