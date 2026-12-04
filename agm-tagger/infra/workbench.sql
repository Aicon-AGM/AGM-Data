BEGIN;
CREATE TABLE IF NOT EXISTS workbench_tasks (
    task_id uuid PRIMARY KEY,
    mode text NOT NULL CHECK (mode IN ('single','look','arena','curated_pair')),
    asset_ids text[] NOT NULL CHECK (cardinality(asset_ids) > 0),
    payload jsonb NOT NULL,
    state text NOT NULL CHECK (state IN ('queued','leased','submitted','arbitration')),
    leased_to text,
    lease_expires_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((leased_to IS NULL) = (lease_expires_at IS NULL))
);
CREATE INDEX IF NOT EXISTS idx_task_queue ON workbench_tasks(mode, state, created_at);
CREATE TABLE IF NOT EXISTS review_verdicts (
    verdict_id uuid PRIMARY KEY,
    task_id uuid NOT NULL REFERENCES workbench_tasks(task_id),
    reviewer_id text NOT NULL,
    idempotency_key text NOT NULL,
    elapsed_ms integer NOT NULL CHECK (elapsed_ms >= 0),
    verdict jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (reviewer_id, idempotency_key),
    UNIQUE (reviewer_id, task_id)
);
CREATE TABLE IF NOT EXISTS honeypot_gold_bank (
    gold_id uuid PRIMARY KEY,
    mode text NOT NULL CHECK (mode IN ('single','look','arena','curated_pair')),
    asset_ids text[] NOT NULL CHECK (cardinality(asset_ids) > 0),
    gold_answer jsonb NOT NULL,
    active boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS reviewer_qa_stats (
    reviewer_id text PRIMARY KEY,
    honeypot_acc double precision CHECK (honeypot_acc BETWEEN 0 AND 1),
    repeat_consistency double precision CHECK (repeat_consistency BETWEEN 0 AND 1),
    ds_weight double precision CHECK (ds_weight >= 0),
    status text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS look_spec_cards (
    look_id text PRIMARY KEY,
    look_name text NOT NULL,
    asset_ids text[] NOT NULL CHECK (cardinality(asset_ids) >= 3),
    spec jsonb NOT NULL,
    cross_shoot_verified boolean NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
COMMIT;
