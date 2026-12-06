-- Match the dashboard's equality predicates and stable ordering.
-- Run with the API stopped: ordinary CREATE INDEX can block concurrent writes.
CREATE INDEX IF NOT EXISTS transactions_stream_step_tx_idx
    ON fraud_platform.transactions (stream_id, step, transaction_id);
CREATE INDEX IF NOT EXISTS transactions_stream_risk_step_tx_idx
    ON fraud_platform.transactions (stream_id, (prediction ->> 'risk_tier'), step, transaction_id);
ANALYZE fraud_platform.transactions;
