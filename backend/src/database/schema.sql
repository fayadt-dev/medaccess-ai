-- MedAccess AI database schema (PostgreSQL 16).
-- Idempotent: safe to apply on every start. Applied by
-- PostgresRepository.create_schema().

CREATE TABLE IF NOT EXISTS interviews (
    id          UUID PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('in_progress', 'completed', 'abandoned')),
    language    TEXT NOT NULL,
    category    TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    interview_id UUID NOT NULL REFERENCES interviews (id) ON DELETE CASCADE,
    turn_index   INTEGER NOT NULL CHECK (turn_index >= 0),
    role         TEXT NOT NULL CHECK (role IN ('patient', 'assistant')),
    content      TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (interview_id, turn_index)
);

-- One snapshot per interview: the PatientState log is append-only, so the
-- latest snapshot contains every earlier one.
CREATE TABLE IF NOT EXISTS patient_states (
    interview_id   UUID PRIMARY KEY REFERENCES interviews (id) ON DELETE CASCADE,
    schema_version TEXT NOT NULL,
    payload        JSONB NOT NULL,
    updated_at     TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS summaries (
    interview_id      UUID PRIMARY KEY REFERENCES interviews (id) ON DELETE CASCADE,
    summary           TEXT NOT NULL,
    orientation_level TEXT NOT NULL,
    generated_at      TIMESTAMPTZ NOT NULL
);
