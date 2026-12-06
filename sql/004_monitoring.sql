CREATE TABLE IF NOT EXISTS fraud_platform.monitoring_runs (
    stream_id text NOT NULL REFERENCES fraud_platform.streams(stream_id),
    reference_sha256 text NOT NULL CHECK (length(reference_sha256)=64),
    model_version text NOT NULL,
    scored_rows bigint NOT NULL CHECK (scored_rows>0),
    report jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (stream_id,reference_sha256)
);
