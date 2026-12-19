"""Download large model assets that are not stored in git.

    python -m scripts.download_models

Fetches models/edge_index.pt from the GitHub release and verifies its SHA-256.
Skips the download when a file with the right hash is already present.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = [
    {
        "path": ROOT / "models" / "edge_index.pt",
        "url": "https://github.com/Fqih/Lynx/releases/download/v0.1.0/edge_index.pt",
        "sha256": "3b4e8a2bc3008875ab4e752e4890a730e08135da05130d48f91fe216bba5b0ac",
    }
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    for asset in ASSETS:
        path: Path = asset["path"]
        if path.exists() and _sha256(path) == asset["sha256"]:
            print(f"ok      {path.relative_to(ROOT)} (already present)")
            continue
        print(f"fetch   {asset['url']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(asset["url"], tmp)
        if _sha256(tmp) != asset["sha256"]:
            tmp.unlink()
            print(f"error   checksum mismatch for {path.name}", file=sys.stderr)
            return 1
        tmp.replace(path)
        print(f"ok      {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
