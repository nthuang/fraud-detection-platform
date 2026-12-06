CREATE SCHEMA IF NOT EXISTS fraud_platform;
CREATE TABLE IF NOT EXISTS fraud_platform.streams (
    stream_id text PRIMARY KEY,
    model_version text NOT NULL,
    max_step integer NOT NULL DEFAULT 0 CHECK (max_step BETWEEN 0 AND 32767)
);
CREATE TABLE IF NOT EXISTS fraud_platform.transactions (
    stream_id text NOT NULL REFERENCES fraud_platform.streams(stream_id),
    transaction_id text NOT NULL,
    step integer NOT NULL CHECK (step BETWEEN 1 AND 32767),
    transaction_type text NOT NULL CHECK (transaction_type IN ('CASH_IN','CASH_OUT','DEBIT','PAYMENT','TRANSFER')),
    amount double precision NOT NULL CHECK (amount >= 0 AND amount < 'Infinity'::double precision),
    recipient_id text NOT NULL,
    features jsonb NOT NULL,
    prediction jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (stream_id, transaction_id)
);
CREATE INDEX IF NOT EXISTS transactions_stream_step_idx ON fraud_platform.transactions(stream_id, step);
CREATE TABLE IF NOT EXISTS fraud_platform.recipient_hour (
    stream_id text NOT NULL REFERENCES fraud_platform.streams(stream_id),
    recipient_id text NOT NULL,
    step integer NOT NULL CHECK (step BETWEEN 1 AND 32767),
    tx_count bigint NOT NULL CHECK (tx_count > 0),
    amount_total double precision NOT NULL CHECK (amount_total >= 0 AND amount_total < 'Infinity'::double precision),
    PRIMARY KEY (stream_id, recipient_id, step)
);
