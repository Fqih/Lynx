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
- **Plug and play**: Lynx keeps its own PostgreSQL schema and maps your data through a
  YAML file, so you never change your production tables. See [docs/INTEGRATION.md](docs/INTEGRATION.md).
- **Any OpenAI-compatible LLM**, or `LLM_MODE=mock` to run fully offline.
- **Operations**: JWT auth and `X-API-Key` for services, rate limiting, Prometheus metrics, Docker Compose, Caddy TLS.

## Screenshots

Seeded demo data, `LLM_MODE=mock`.

![Dashboard](docs/assets/screens/dashboard.png)

![Transaction detail](docs/assets/screens/transaction.png)

More: [monitoring](docs/assets/screens/monitoring.png), [audit trail](docs/assets/screens/audit.png), [login](docs/assets/screens/login.png).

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

### Try it in five minutes (Docker, no accounts needed)

```bash
git clone https://github.com/Fqih/Lynx.git && cd Lynx
python3 -m scripts.download_models          # fetches models/edge_index.pt (78 MB) from the release
docker compose -f docker-compose.dev.yml up --build
docker compose -f docker-compose.dev.yml exec lynx-api python -m scripts.seed_demo
```

Open <http://127.0.0.1:8000> and log in as `demo` / `demo-pass` (or `dashboard` /
`dashboard-pass`). Explanations are placeholders because `LLM_MODE=mock`; export
`LLM_MODE=live` and `LLM_API_KEY` before `up` for real ones.

### Run from source

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), PostgreSQL, a Memgraph
instance, and an LLM key (or `LLM_MODE=mock`).

```bash
cp .env.example .env        # fill in real values; never commit .env
uv sync --frozen
uv run python -m scripts.download_models
uv run python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Tables are created automatically on first start. Set `COOKIE_SECURE=false` in `.env`
for local HTTP.

### Connect your own data

You do not alter your production schema. Send transactions with an API key, and/or
import labelled history through a column-mapping file:

```bash
python -m scripts.sync_source --config config/source.yaml --dry-run
python -m scripts.evaluate --limit 2000     # see how the model scores on YOUR data
```

Details: [docs/INTEGRATION.md](docs/INTEGRATION.md).
Configuration reference: [docs/CONFIGURATION.md](docs/CONFIGURATION.md).
Deployment: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Tests

```bash
uv run --with pytest --with pytest-asyncio --with httpx pytest tests/ -v
# optional: tests against a real PostgreSQL
LYNX_TEST_PG_DSN=postgresql://postgres:pw@127.0.0.1:5432/postgres uv run --with pytest --with httpx pytest tests/test_postgres_integration.py
```

External services (PostgreSQL, Memgraph, DeepSeek) are mocked, so no
infrastructure is needed. CI also runs `ruff check` and `ruff format --check`.

## Project layout

```
api/routes/     FastAPI routers (auth, transactions, stats, audit, reports, ...)
core/           GAT model, inference, explainer, rate limiting
services/       PostgreSQL, Memgraph, and LLM integrations
static/         Web frontend (login, demo, dashboard, monitoring)
models/         GAT weights and CTGAN generator (edge_index.pt is downloaded)
data/           Scaler, feature columns, user and merchant statistics
config/         Decision threshold, source mapping example
docs/           Model card, data dictionary, configuration, deployment
notebook/       Experiment notebooks
schema/         Versioned SQL migrations (Lynx's own tables)
scripts/        Sync, seed, evaluate, model download, and maintenance scripts
prometheus/     Prometheus scrape config
tests/          Pytest suite
```

## Documentation

- [Model card](docs/MODEL_CARD.md): architecture, data, metrics, limitations
- [Experiment results](docs/RESULTS.md): GCN vs GAT vs GraphSAGE, training setup, caveats
- [Data dictionary](docs/DATA_DICTIONARY.md)
- [Integrating with your system](docs/INTEGRATION.md)
- [API reference](docs/API.md) and [openapi.json](docs/openapi.json)
- [Configuration](docs/CONFIGURATION.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Changelog](CHANGELOG.md), [Contributing](CONTRIBUTING.md), [Security policy](SECURITY.md)

## Limitations

- Reported metrics (GAT: F1 0.933, ROC-AUC 0.992) are on a balanced sample, not the
  real 0.12% fraud rate, from a single random split. Precision will be lower in
  production. See [docs/RESULTS.md](docs/RESULTS.md) and run `scripts/evaluate.py` on your data.
- The model was trained on one synthetic public dataset and will drift on other data.
- LLM explanations are generated text. They can be wrong and must not be the
  sole basis for blocking a customer.
- The training data (IBM credit-card transactions) has its own license; check it
  before redistributing the weights or derived data.

## Security

Report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE) © 2026 Fqih
