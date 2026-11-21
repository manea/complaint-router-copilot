-- Migration 001: Initial schema for Complaint Router & Agent Copilot
-- Requires PostgreSQL 16+ with pgvector extension.
-- Privacy invariant: audit_logs NEVER stores raw complaint text, draft text, or customer_id.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS resolved_cases (
    case_id TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    resolution TEXT NOT NULL,
    queue TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'medium',
    tags JSONB NOT NULL DEFAULT '[]'::jsonb,
    embedding vector(384) NOT NULL,
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(subject, '') || ' ' || coalesce(body, ''))
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_resolved_cases_client_queue
    ON resolved_cases (client_id, queue);

CREATE INDEX IF NOT EXISTS idx_resolved_cases_embedding_hnsw
    ON resolved_cases USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_resolved_cases_tsv
    ON resolved_cases USING gin (search_tsv);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'needs_review', 'resolved', 'discarded')),
    queue TEXT NOT NULL,
    queue_confidence DOUBLE PRECISION NOT NULL CHECK (queue_confidence >= 0.0 AND queue_confidence <= 1.0),
    queue_probabilities JSONB NOT NULL DEFAULT '{}'::jsonb,
    priority TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'critical')),
    priority_score DOUBLE PRECISION NOT NULL,
    priority_confidence DOUBLE PRECISION NOT NULL,
    escalate BOOLEAN NOT NULL DEFAULT FALSE,
    escalate_probability DOUBLE PRECISION NOT NULL,
    needs_review BOOLEAN NOT NULL DEFAULT FALSE,
    threshold_used DOUBLE PRECISION NOT NULL,
    model_id TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
    similar_cases JSONB NOT NULL DEFAULT '[]'::jsonb,
    initial_draft_text TEXT,
    latest_draft_text TEXT,
    last_checked_hash CHAR(64),
    last_check_result JSONB,
    outcome TEXT CHECK (outcome IS NULL OR outcome IN ('sent_unchanged', 'edited', 'discarded')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tickets_client_status_priority
    ON tickets (client_id, status, priority, created_at);

CREATE INDEX IF NOT EXISTS idx_tickets_needs_review
    ON tickets (client_id, needs_review)
    WHERE needs_review = TRUE;

CREATE TABLE IF NOT EXISTS draft_versions (
    version_id BIGSERIAL PRIMARY KEY,
    ticket_id TEXT NOT NULL REFERENCES tickets(ticket_id) ON DELETE CASCADE,
    draft_text TEXT NOT NULL,
    draft_hash CHAR(64) NOT NULL,
    all_passed BOOLEAN NOT NULL DEFAULT FALSE,
    can_send BOOLEAN NOT NULL DEFAULT FALSE,
    check_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_id TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_draft_versions_ticket_hash
    ON draft_versions (ticket_id, draft_hash);

-- Strictly PII-free audit table: NO customer_id, NO complaint text, NO draft text.
CREATE TABLE IF NOT EXISTS audit_logs (
    event_id TEXT PRIMARY KEY,
    ticket_id TEXT NOT NULL REFERENCES tickets(ticket_id) ON DELETE CASCADE,
    client_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (
        event_type IN ('routed', 'reviewed', 'drafted', 'checked', 'sent', 'discarded')
    ),
    queue TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'critical')),
    needs_review BOOLEAN NOT NULL DEFAULT FALSE,
    outcome TEXT CHECK (outcome IS NULL OR outcome IN ('sent_unchanged', 'edited', 'discarded')),
    draft_hash CHAR(64),
    model_id TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_ticket_time
    ON audit_logs (ticket_id, created_at);

CREATE TABLE IF NOT EXISTS user_study_events (
    event_id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    participant_id TEXT NOT NULL,
    client_id TEXT NOT NULL,
    session_order TEXT NOT NULL CHECK (session_order IN ('copilot_first', 'manual_first')),
    item_index INTEGER NOT NULL CHECK (item_index >= 0),
    ticket_id TEXT NOT NULL REFERENCES tickets(ticket_id) ON DELETE CASCADE,
    condition TEXT NOT NULL CHECK (condition IN ('copilot', 'manual')),
    blind_id TEXT NOT NULL UNIQUE,
    reply_text TEXT,
    handling_time_ms INTEGER CHECK (handling_time_ms IS NULL OR handling_time_ms >= 100),
    submitted_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_user_study_session_item
    ON user_study_events (session_id, item_index);
