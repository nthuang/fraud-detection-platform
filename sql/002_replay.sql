CREATE TABLE IF NOT EXISTS fraud_platform.replay_checkpoints (
    stream_id text PRIMARY KEY REFERENCES fraud_platform.streams(stream_id),
    source_sha256 text NOT NULL,
    start_step integer NOT NULL,
    end_step integer NOT NULL,
    next_row bigint NOT NULL DEFAULT 0 CHECK (next_row >= 0),
    history_rows bigint NOT NULL DEFAULT 0 CHECK (history_rows >= 0),
    scored_rows bigint NOT NULL DEFAULT 0 CHECK (scored_rows >= 0),
    completed boolean NOT NULL DEFAULT false,
    CHECK (start_step BETWEEN 1 AND 32767 AND end_step BETWEEN start_step AND 32767),
    CHECK (next_row = history_rows + scored_rows)
);
CREATE TABLE IF NOT EXISTS fraud_platform.replay_outcomes (
    stream_id text NOT NULL,
    transaction_id text NOT NULL,
    source_row bigint NOT NULL CHECK (source_row >= 0),
    is_fraud smallint NOT NULL CHECK (is_fraud IN (0, 1)),
    PRIMARY KEY (stream_id, transaction_id),
    UNIQUE (stream_id, source_row),
    FOREIGN KEY (stream_id, transaction_id) REFERENCES fraud_platform.transactions(stream_id, transaction_id)
);
