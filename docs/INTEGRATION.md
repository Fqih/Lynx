# Integrating Lynx with your system

Lynx is designed to sit beside an existing system. You do not change your
production database or schema. Lynx keeps its own tables and you tell it how
your data maps onto the fields it needs.

## What Lynx touches

| Place | Access |
|---|---|
| Your production database | **Read-only**, and only if you run the history sync. Use a read-only account. |
| Lynx's own PostgreSQL schema (`lynx` by default) | Creates and writes its tables (`transactions`, `log_current`, `reports`, `ai_request_logs`). |
| Memgraph | Lynx-owned graph. Point it at a dedicated instance. |

The schema name comes from `LYNX_DB_SCHEMA`. It can live in the same database
as your data (default: a separate `lynx` schema) or in its own database.
Tables are created automatically at startup by versioned migrations in
`schema/migrations/`; applied versions are tracked in `schema_migrations`.

Already have Lynx tables in `public` (an older deployment)? Set
`LYNX_DB_SCHEMA=public`. Migrations only create what is missing.

## The fields Lynx needs

| Field | Required | Notes |
|---|---|---|
| `user_id` | yes | Integer. Non-numeric ids (UUID, email) are hashed to a stable 63-bit integer. |
| `merchant_name` | yes | Text. |
| `amount` | yes | Numeric. Use `amount_scale` if your unit differs from the training data. |
| `timestamp` | yes | ISO 8601 or a datetime. Hour, weekday and weekend flags are derived from it. |
| `is_fraud` | for history | 0/1 label. Which values count as fraud is configurable. |
| `mcc`, `zip`, `is_online`, `use_chip`, `has_error` | no | Missing values default to 0 or null. |

## Path 1: send live transactions (no database access needed)

Set `LYNX_API_KEYS` (comma-separated) and call the API from your system:

```bash
curl -X POST https://your-lynx/api/transactions/submit \
  -H "X-API-Key: $LYNX_KEY" -H "Content-Type: application/json" \
  -d '{"user_id": 42, "merchant_name": "Toko A", "amount": 129.5, "hour": 23,
       "mcc": 5999, "is_online": true, "use_chip": false, "has_error": false}'
# -> {"log_id": 123, ...}; analysis runs in the background

curl -H "X-API-Key: $LYNX_KEY" https://your-lynx/api/transactions/123
```

`GET /api/transactions/{log_id}` returns the prediction, risk level,
saliency, attention weights, and the explanation once analysis finishes.

## Path 2: import your labelled history

Labelled history gives Lynx user and merchant fraud rates. Copy
`config/source.example.yaml` to `config/source.yaml` and edit the mapping.
Either write a `SELECT` that aliases your columns, or name a table and map
columns directly. CSV files work the same way.

```bash
export SOURCE_DATABASE_URL=postgresql://readonly:...@your-db/prod
python -m scripts.sync_source --config config/source.yaml --dry-run   # validate only
python -m scripts.sync_source --config config/source.yaml             # import
python -m scripts.sync_source --config config/source.yaml --since 2026-06-01
```

The dry run reports how many rows are valid, skipped (with sample errors),
and how many are labelled fraud. Nothing is written until you drop `--dry-run`.
The source connection is opened with `default_transaction_read_only=on`.

## Path 3: try it with fake data

```bash
python -m scripts.download_models
docker compose -f docker-compose.dev.yml up --build
docker compose -f docker-compose.dev.yml exec lynx-api python -m scripts.seed_demo
```

## Choosing an LLM provider

Any OpenAI-compatible API works:

```bash
LLM_BASE_URL=https://api.openai.com/v1   # or your own gateway / vLLM / Ollama
LLM_API_KEY=...
LLM_AGENT_MODEL=gpt-4o-mini              # needs function calling
LLM_SYNTH_MODEL=gpt-4o
```

`LLM_MODE=mock` runs everything offline with placeholder explanations.

## Model fit: read this before trusting scores

The bundled GAT was trained on one public dataset with a fixed 14-feature
layout and scaler. Scores on very different data (other currencies, other
fraud patterns) are not meaningful until you retrain or at least re-tune the
threshold. `python -m scripts.evaluate` measures the model on your own
labelled history so you can see how it performs before relying on it.
