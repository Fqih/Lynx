# Lynx Data Dictionary

This document defines every column exposed by the API and persisted in
PostgreSQL. Features that go into the GAT model are flagged with **[MODEL]**.

## Transaction table (`transactions`)

| Column             | Type           | Source        | Description                                              |
|--------------------|----------------|---------------|----------------------------------------------------------|
| `log_id`           | BIGSERIAL PK   | DB            | Auto-incrementing transaction id                        |
| `user_id`          | BIGINT         | IBM dataset    | Stable user/card identifier                              |
| `merchant_name`    | TEXT           | IBM dataset    | Merchant string (post-cleaning, lower-cased)             |
| `amount_log`       | DOUBLE PRECISION | derived    | **[MODEL]** `log(1 + amount)`                            |
| `time_delta_log`   | DOUBLE PRECISION | derived    | **[MODEL]** `log(1 + seconds since prev tx)`             |
| `hour`             | SMALLINT       | derived       | **[MODEL]** Hour of day (0..23)                          |
| `day_of_week`      | SMALLINT       | derived       | **[MODEL]** Day of week (0=Mon..6=Sun)                   |
| `is_weekend`       | SMALLINT       | derived       | **[MODEL]** 1 if Sat/Sun, else 0                         |
| `mcc`              | DOUBLE PRECISION | IBM dataset  | **[MODEL]** Merchant category code (numeric)             |
| `zip`              | DOUBLE PRECISION | IBM dataset  | **[MODEL]** Postal code (numeric, may be missing)        |
| `is_online`        | SMALLINT       | IBM dataset    | **[MODEL]** 1 if card-not-present / online               |
| `use_chip`         | SMALLINT       | IBM dataset    | **[MODEL]** 1 if chip was used                           |
| `has_error`        | SMALLINT       | IBM dataset    | **[MODEL]** 1 if transaction errored                     |
| `user_tx_count`    | BIGINT         | derived       | **[MODEL]** Lifetime tx count for this user              |
| `tx_count_1h`      | BIGINT         | derived       | **[MODEL]** Sliding-window tx count in last 1h           |
| `merchant_fraud_rate` | DOUBLE PRECISION | derived | **[MODEL]** 0..1, prior fraud rate from training labels  |
| `amount_zscore_user` | DOUBLE PRECISION | derived | **[MODEL]** z-score of amount within user's history       |
| `prediction_label` | TEXT NULL      | derived       | "FRAUD" / "NON-FRAUD" set by `analyze_transaction`        |
| `confidence_score` | DOUBLE PRECISION NULL | derived | fraud_prob from GAT inference                            |
| `risk_level`       | TEXT NULL      | derived       | "low" / "medium" / "high" — see `_get_risk_level`         |
| `ai_explanation`   | TEXT NULL      | derived       | LLM-generated explanation (post analysis)                 |
| `review_status`    | TEXT NULL      | user input    | "approved" / "rejected" after reviewer action             |
| `created_at`       | TIMESTAMPTZ    | DB            | Insertion time                                           |
| `notified_at`      | TIMESTAMPTZ NULL | DB         | When notification was sent (marks tx as read)             |

## Memgraph nodes & edges

### Node: `User`
- `user_id: int` (property)

### Node: `Merchant`
- `merchant: string` (property)
- `fraud_rate: float` (synced from PostgreSQL on insert / analysis)

### Edge: `(User)-[:TRANSACTED_WITH {amount, hour, is_online, is_fraud}]->(Merchant)`
- Edge created when a transaction is inserted.
- `is_fraud` defaults to false at submit time, set true after analysis if FRAUD.

## Aggregation tables (cached stats)

| File                       | Columns                                  | Used by                                    |
|----------------------------|------------------------------------------|--------------------------------------------|
| `data/user_stats.csv`      | user_id, mean_amount, std_amount, count  | `Amount_zscore_user` feature                |
| `data/merch_stats.csv`     | merchant_name, mean_amount, std_amount, count | (future use)                       |
| `data/merchant_fraud_rate.csv` | merchant_name, fraud_rate             | `Merchant_FraudRate` feature at submit time |

## Feature flags (env vars)

The application reads the following env vars; see `.env.example` for the full
list with safe defaults:

| Variable             | Purpose                                                              |
|----------------------|----------------------------------------------------------------------|
| `SECRET_KEY`         | JWT signing key (required, no default)                                |
| `COOKIE_SECURE`      | Set `Secure` flag on auth cookie (true in prod, false in dev)         |
| `DEMO_USERNAME` / `DEMO_PASSWORD`     | Credentials for `/demo` role                       |
| `DASHBOARD_USERNAME` / `DASHBOARD_PASSWORD` | Credentials for `/dashboard` role               |
| `DEEPSEEK_API_KEY`   | API key for DeepSeek LLM                                              |
| `LIVE_GRAPH_WINDOW`  | FIFO eviction cap for live transaction nodes (default 5000)          |

## Sensitive data handling

- The bundled training data is synthetic and contains no real personal data.
  When you connect your own data, Lynx stores only the fields listed above; never
  send card numbers.
- `Zip` may carry demographic signal — see MODEL_CARD.md "Ethical Considerations".
- All API endpoints are JWT-gated; cookies are `httponly` and `secure` in prod.
