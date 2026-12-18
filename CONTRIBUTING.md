# Contributing

Thanks for your interest in Lynx. Issues and pull requests are welcome.

## Setup

```bash
git clone https://github.com/Fqih/Lynx.git && cd Lynx
uv sync --frozen
```

## Before opening a pull request

```bash
uvx ruff check .
uvx ruff format --check .
uv run --with pytest --with pytest-asyncio --with httpx pytest tests/
```

- Add or update tests for behavior changes. External services are mocked in `tests/conftest.py`.
- Keep each pull request to one logical change.
- Commit messages use `type: description` (feat, fix, refactor, docs, test, chore, perf, ci), imperative mood, up to 72 characters.
- Never commit secrets, `.env` files, keys, or real customer data.

## Reporting bugs

Open an issue with steps to reproduce, expected and actual behavior, and your
Python and OS versions. For security problems, follow [SECURITY.md](SECURITY.md)
instead of opening a public issue.

By contributing you agree that your work is released under the [MIT license](LICENSE).
