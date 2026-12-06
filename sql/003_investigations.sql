CREATE TABLE IF NOT EXISTS fraud_platform.investigation_runs (
    stream_id text NOT NULL REFERENCES fraud_platform.replay_checkpoints(stream_id),
    strategy text NOT NULL CHECK (strategy IN ('probability','expected_value')),
    model_version text NOT NULL,
    capacity_rate double precision NOT NULL CHECK (capacity_rate BETWEEN 0 AND 1),
    preventable_fraction double precision NOT NULL CHECK (preventable_fraction BETWEEN 0 AND 1),
    investigation_cost double precision NOT NULL CHECK (investigation_cost >= 0 AND investigation_cost < 'Infinity'::double precision),
    decision_threshold double precision NOT NULL CHECK (decision_threshold BETWEEN 0 AND 1),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (stream_id,strategy)
);
CREATE TABLE IF NOT EXISTS fraud_platform.investigation_windows (
    stream_id text NOT NULL,
    strategy text NOT NULL,
    start_step integer NOT NULL,
    end_step integer NOT NULL CHECK (end_step BETWEEN start_step AND start_step+23),
    transactions integer NOT NULL CHECK (transactions >= 0),
    eligible integer NOT NULL CHECK (eligible BETWEEN 0 AND transactions),
    capacity integer NOT NULL CHECK (capacity BETWEEN 0 AND transactions),
    selected integer NOT NULL CHECK (selected BETWEEN 0 AND LEAST(eligible,capacity)),
    PRIMARY KEY (stream_id,strategy,start_step),
    FOREIGN KEY (stream_id,strategy) REFERENCES fraud_platform.investigation_runs(stream_id,strategy)
);
CREATE TABLE IF NOT EXISTS fraud_platform.investigation_cases (
    stream_id text NOT NULL,
    strategy text NOT NULL,
    transaction_id text NOT NULL,
    window_start integer NOT NULL,
    priority_rank integer NOT NULL CHECK (priority_rank > 0),
    priority_score double precision NOT NULL CHECK (priority_score >= 0 AND priority_score < 'Infinity'::double precision),
    status text NOT NULL DEFAULT 'open' CHECK (status IN ('open','in_review','closed')),
    disposition text CHECK (disposition IN ('suspected_fraud','cleared','inconclusive')),
    revision integer NOT NULL DEFAULT 0 CHECK (revision >= 0),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((status='closed') = (disposition IS NOT NULL)),
    PRIMARY KEY (stream_id,strategy,transaction_id),
    UNIQUE (stream_id,strategy,window_start,priority_rank),
    FOREIGN KEY (stream_id,strategy,window_start) REFERENCES fraud_platform.investigation_windows(stream_id,strategy,start_step),
    FOREIGN KEY (stream_id,transaction_id) REFERENCES fraud_platform.transactions(stream_id,transaction_id)
);
CREATE INDEX IF NOT EXISTS investigation_cases_status_idx ON fraud_platform.investigation_cases(stream_id,strategy,status,window_start,priority_rank);
CREATE TABLE IF NOT EXISTS fraud_platform.investigation_events (
    stream_id text NOT NULL,
    strategy text NOT NULL,
    transaction_id text NOT NULL,
    revision integer NOT NULL CHECK (revision > 0),
    previous_status text NOT NULL,
    new_status text NOT NULL,
    disposition text,
    actor text NOT NULL,
    note text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (stream_id,strategy,transaction_id,revision),
    FOREIGN KEY (stream_id,strategy,transaction_id) REFERENCES fraud_platform.investigation_cases(stream_id,strategy,transaction_id)
);
