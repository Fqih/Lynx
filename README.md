<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
    <img src="docs/assets/logo-light.svg" alt="Lynx logo" width="160">
  </picture>
</p>

<h1 align="center">Lynx</h1>

[![CI](https://github.com/Fqih/Lynx/actions/workflows/ci.yml/badge.svg)](https://github.com/Fqih/Lynx/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

Lynx scores credit-card transactions for fraud with a Graph Attention Network
(GAT) and explains each decision with an agentic LLM pipeline. It ships as a
FastAPI service with a small web dashboard.

Lynx began as an undergraduate thesis project: *GAT-based fraud detection with
agentic explanations (LLM + function calling)*. It is research-grade software,
not a production fraud system. Read [Limitations](#limitations) before using it.

## Features

- **GAT inference**: 3-layer GAT over a transaction graph, CPU-friendly (about 94k parameters).
- **Explainability**: gradient saliency per feature and attention weights per neighbor.
- **Agentic explanations**: user and merchant analyst agents run a ReAct-style
  loop with function tools, then a senior agent synthesizes the final report.
- **Suspicious-activity report (SAR) drafts**: generated on analyst request, not automatically.
- **Audit trail** of analyst actions and LLM calls.
- **Operations**: JWT auth, rate limiting, Prometheus metrics, Docker Compose, Caddy TLS.

## Architecture

```mermaid
flowchart TD
    Client([Client]) -->|HTTPS| Caddy[Caddy<br/>reverse proxy + TLS]
    Caddy --> API[FastAPI<br/>Lynx API]
    API --> PG[(PostgreSQL<br/>transactions, users, merchants)]
    API --> MG[(Memgraph<br/>graph traversal)]
    API --> GAT[GAT model .pth]
    GAT --> XAI[Saliency + attention]
    API --> Agents

    subgraph Agents[DeepSeek agentic XAI - function-calling loop]
        UA[User analyst<br/>deepseek-chat, ReAct]
        MA[Merchant analyst<br/>deepseek-chat, ReAct]
        SS[Senior synthesizer<br/>deepseek-reasoner]
        UA --> SS
        MA --> SS
    end

    UA -. tools .-> PG
    MA -. tools .-> PG
    UA -. tools .-> MG
```

Agent tools (see `services/llm_service.py`):

| Tool | Source | Purpose |
|---|---|---|
| `query_user_history` | PostgreSQL | User transaction history |
| `get_user_fraud_rate` | PostgreSQL | User fraud rate |
| `get_merchant_fraud_rate` | PostgreSQL | Merchant fraud rate |
| `get_merchant_tx_history` | PostgreSQL | Merchant transaction history |
| `get_bfs_neighbors` | Memgraph | Graph neighbors of a user |
| `get_degree_centrality` | Memgraph | User-merchant degree centrality |

The loop is capped by `MAX_AGENT_ITERATIONS=5` and `MAX_TOOL_CALLS_PER_LOOP=8`
to bound cost.

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), a PostgreSQL
database, a Memgraph instance, and a DeepSeek API key.

```bash
git clone https://github.com/Fqih/Lynx.git
cd Lynx
cp .env.example .env        # fill in real values; never commit .env
uv sync --frozen
uv run python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000`. Set `COOKIE_SECURE=false` in `.env` for local HTTP.
Configuration reference: [docs/CONFIGURATION.md](docs/CONFIGURATION.md).
Deployment: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Tests

```bash
uv run --with pytest --with pytest-asyncio --with httpx pytest tests/ -v
```

External services (PostgreSQL, Memgraph, DeepSeek) are mocked, so no
infrastructure is needed. CI also runs `ruff check` and `ruff format --check`.

## Project layout

```
api/routes/     FastAPI routers (auth, transactions, stats, audit, reports, ...)
core/           GAT model, inference, explainer, rate limiting
services/       PostgreSQL, Memgraph, and LLM integrations
static/         Web frontend (login, demo, dashboard, monitoring)
models/         GAT weights, edge index, CTGAN generator
data/           Scaler, feature columns, user and merchant statistics
config/         Decision threshold
docs/           Model card, data dictionary, configuration, deployment
notebook/       Experiment notebooks
scripts/        Maintenance and data-loading scripts
prometheus/     Prometheus scrape config
tests/          Pytest suite
```

## Documentation

- [Model card](docs/MODEL_CARD.md): architecture, data, metrics, limitations
- [Data dictionary](docs/DATA_DICTIONARY.md)
- [Configuration](docs/CONFIGURATION.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Changelog](CHANGELOG.md), [Contributing](CONTRIBUTING.md), [Security policy](SECURITY.md)

## Limitations

- Metrics in the model card come from a single held-out split during thesis
  work; re-evaluate before relying on them.
- The model was trained on one public dataset and will drift on other data.
- LLM explanations are generated text. They can be wrong and must not be the
  sole basis for blocking a customer.
- The training data is subject to its original dataset license; check it
  before redistributing the weights or derived data.

## Security

Report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE) © 2026 Fqih
