-- Lynx core schema. Idempotent: safe to run against an existing database.
-- Applied by services/migrate.py inside the schema named by LYNX_DB_SCHEMA.

-- Historical, labelled transactions (used for fraud rates and graph priors).
CREATE TABLE IF NOT EXISTS transactions (
    tx_id               BIGSERIAL PRIMARY KEY,
    user_id             BIGINT           NOT NULL,
    merchant_name       TEXT             NOT NULL,
    amount              DOUBLE PRECISION,
    amount_log          DOUBLE PRECISION,
    "timestamp"         TIMESTAMP,
    hour                INTEGER,
    day_of_week         INTEGER,
    is_weekend          INTEGER,
    mcc                 DOUBLE PRECISION,
    zip                 DOUBLE PRECISION,
    is_online           INTEGER DEFAULT 0,
    use_chip            INTEGER DEFAULT 0,
    has_error           INTEGER DEFAULT 0,
    is_fraud            INTEGER NOT NULL DEFAULT 0
);

-- Live transactions plus their analysis results.
CREATE TABLE IF NOT EXISTS log_current (
    log_id                BIGSERIAL PRIMARY KEY,
    user_id               BIGINT           NOT NULL,
    merchant_name         TEXT             NOT NULL,
    amount_log            DOUBLE PRECISION,
    time_delta_log        DOUBLE PRECISION,
    hour                  INTEGER,
    day_of_week           INTEGER,
    is_weekend            INTEGER,
    mcc                   DOUBLE PRECISION,
    zip                   DOUBLE PRECISION,
    is_online             INTEGER DEFAULT 0,
    use_chip              INTEGER DEFAULT 0,
    is_swipe              INTEGER DEFAULT 0,
    has_error             INTEGER DEFAULT 0,
    user_tx_count         BIGINT  DEFAULT 0,
    merchant_fraud_rate   DOUBLE PRECISION DEFAULT 0,
    prediction_label      TEXT,
    confidence_score      DOUBLE PRECISION,
    risk_level            TEXT,
    ai_explanation        TEXT,
    saliency_json         JSONB,
    attention_json        JSONB,
    agent_trace_json      JSONB,
    inference_duration_ms NUMERIC(10,2),
    review_status         TEXT DEFAULT 'pending',
    reviewed_by           TEXT,
    reviewed_at           TIMESTAMP,
    is_notified           BOOLEAN DEFAULT FALSE,
    detected_at           TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ai_request_logs (
    log_id            BIGSERIAL PRIMARY KEY,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model             TEXT        NOT NULL,
    caller            TEXT        NOT NULL,
    log_current_id    BIGINT      NULL REFERENCES log_current(log_id) ON DELETE SET NULL,
    prompt_tokens     INTEGER     NOT NULL DEFAULT 0,
    completion_tokens INTEGER     NOT NULL DEFAULT 0,
    total_tokens      INTEGER     NOT NULL DEFAULT 0,
    cost_usd          NUMERIC(12,8) NOT NULL DEFAULT 0,
    duration_ms       INTEGER     NOT NULL DEFAULT 0,
    status            TEXT        NOT NULL,
    error_message     TEXT        NULL,
    request_id        TEXT        NULL
);

CREATE TABLE IF NOT EXISTS reports (
    id                SERIAL PRIMARY KEY,
    log_id            BIGINT NOT NULL REFERENCES log_current(log_id) ON DELETE CASCADE,
    sar_json          JSONB   NOT NULL,
    status            VARCHAR(20) NOT NULL DEFAULT 'completed',
    error_message     TEXT,
    generated_at      TIMESTAMP NOT NULL DEFAULT NOW(),
    pdf_generated_at  TIMESTAMP,
    UNIQUE(log_id)
);
