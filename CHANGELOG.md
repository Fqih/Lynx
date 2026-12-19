# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Own PostgreSQL schema (`LYNX_DB_SCHEMA`) with versioned migrations (`schema/migrations`); no more manual DDL.
- Source mapping (`config/source.yaml`) and `scripts/sync_source.py` to import labelled history from a read-only database or CSV.
- `X-API-Key` authentication (`LYNX_API_KEYS`) for service clients on transaction endpoints.
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_AGENT_MODEL`, `LLM_SYNTH_MODEL` for any OpenAI-compatible provider; `LLM_MODE=mock` for offline runs.
- `docker-compose.dev.yml`, `scripts/seed_demo.py`, `scripts/evaluate.py`, `scripts/download_models.py`, `scripts/export_openapi.py`.
- Docs: integration guide, API reference, Indonesian README. CI runs PostgreSQL integration tests; Dependabot, pre-commit, release workflow.

### Changed
- Model card corrected: the training data is the IBM credit-card transactions dataset (not IEEE-CIS), with the actual graph construction and metrics. New `docs/RESULTS.md`, training notebook (with outputs) in `docs/notebooks/`, result figures in `docs/assets/results/`.
- `models/edge_index.pt` is no longer in git; download it with `scripts/download_models.py`.
- Memgraph and LLM settings are no longer required at import time.
- Notebook outputs stripped.

### Security
- Redacted database passwords and server IPs that were present in `notebook/*.ipynb` source cells (rotate any credential that ever appeared there).

### Fixed
- Flaky tests: background warm-up tasks consumed test mocks (`LYNX_DISABLE_BACKGROUND_INIT`); the `client` fixture leaked a patched `get_conn`; a stale mock in the explainer-failure test. No `xfail` markers remain.

## [0.1.0] - 2026-12-18

First public release.

### Added
- GAT fraud classifier with saliency and attention explanations.
- Agentic LLM explanation pipeline (user and merchant analysts, senior synthesizer).
- SAR draft generation on analyst request.
- Audit trail, Prometheus metrics, JWT auth, and rate limiting.
- Docker Compose deployment with Caddy and Prometheus.
- Model card, data dictionary, configuration and deployment docs.

### Fixed
- `GET /model/status` raised `NameError` because `time` was not imported.

### Removed
- Hardcoded Memgraph credentials from `scripts/populate_memgraph.py`; the
  script now requires `MEMGRAPH_USER` and `MEMGRAPH_PASSWORD`.

