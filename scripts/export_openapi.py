"""Regenerate docs/openapi.json and docs/API.md from the FastAPI app.

python -m scripts.export_openapi
"""

import json
import os
from pathlib import Path

# Importing the app needs these set; the values are irrelevant for schema export.
for key, val in {
    "SECRET_KEY": "docs",
    "POSTGRES_HOST": "x",
    "POSTGRES_USER": "x",
    "POSTGRES_PASSWORD": "x",
    "LLM_MODE": "mock",
    "LYNX_DISABLE_BACKGROUND_INIT": "1",
}.items():
    os.environ.setdefault(key, val)

from main import app  # noqa: E402

DOCS = Path(__file__).resolve().parent.parent / "docs"


def main() -> None:
    spec = app.openapi()
    (DOCS / "openapi.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# API reference",
        "",
        "Generated from the FastAPI app by `python -m scripts.export_openapi`.",
        "The full machine-readable spec is [openapi.json](openapi.json); a running",
        "server also serves interactive docs at `/docs`.",
        "",
        "Browser clients authenticate with the cookie from `POST /api/auth/login`.",
        "Machine clients can send `X-API-Key` (see `LYNX_API_KEYS`) on transaction endpoints.",
        "",
    ]
    by_tag: dict[str, list[tuple[str, str, str]]] = {}
    for path, ops in sorted(spec["paths"].items()):
        for method, op in ops.items():
            if method not in {"get", "post", "put", "patch", "delete"}:
                continue
            tag = (op.get("tags") or ["other"])[0]
            summary = (op.get("summary") or op.get("description") or "").strip().split("\n")[0]
            by_tag.setdefault(tag, []).append((method.upper(), path, summary))
    for tag in sorted(by_tag):
        lines += [f"## {tag}", "", "| Method | Path | Summary |", "|---|---|---|"]
        lines += [
            f"| {m} | `{p}` | {s} |" for m, p, s in sorted(by_tag[tag], key=lambda r: (r[1], r[0]))
        ]
        lines.append("")
    (DOCS / "API.md").write_text("\n".join(lines))
    print(f"wrote docs/openapi.json and docs/API.md ({sum(map(len, by_tag.values()))} operations)")


if __name__ == "__main__":
    main()
