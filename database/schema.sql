-- TenderGuard AI — SQLite schema (Phase 7)
-- FRD §6.2 core entities + users, reports, supplier profiles.
-- Uploaded PDF bytes are NEVER stored — only metadata (privacy default).

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    user_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT,                       -- NULL for local single-user mode
    salt          TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS tender_documents (
    document_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    filename          TEXT NOT NULL,
    role              TEXT NOT NULL CHECK (role IN ('original', 'amended')),
    page_count        INTEGER,
    file_size_bytes   INTEGER,
    extraction_status TEXT NOT NULL DEFAULT 'pending',
    tender_reference  TEXT,
    created_at        TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS analyses (
    analysis_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          INTEGER REFERENCES users(user_id) ON DELETE SET NULL,
    original_doc_id  INTEGER REFERENCES tender_documents(document_id) ON DELETE SET NULL,
    amended_doc_id   INTEGER REFERENCES tender_documents(document_id) ON DELETE SET NULL,
    mode             TEXT NOT NULL CHECK (mode IN ('Revised Tender', 'Standalone Corrigendum')),
    model_version    TEXT,
    status           TEXT NOT NULL DEFAULT 'completed',
    warnings         TEXT,                    -- JSON list
    consent_to_save  INTEGER NOT NULL DEFAULT 0 CHECK (consent_to_save IN (0, 1)),
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS changes (
    change_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id     INTEGER NOT NULL REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    old_text        TEXT NOT NULL DEFAULT '',
    new_text        TEXT NOT NULL DEFAULT '',
    old_page        INTEGER,
    new_page        INTEGER,
    change_type     TEXT NOT NULL CHECK (change_type IN ('added', 'removed', 'modified')),
    match_score     REAL,
    category        TEXT,
    confidence      REAL,                     -- NULL when model cannot provide it
    clause_ref      TEXT,
    review_required INTEGER NOT NULL DEFAULT 0 CHECK (review_required IN (0, 1)),
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS impact_assessments (
    impact_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    change_id   INTEGER NOT NULL UNIQUE REFERENCES changes(change_id) ON DELETE CASCADE,
    priority    TEXT NOT NULL CHECK (priority IN ('Critical', 'High', 'Medium', 'Low')),
    rationale   TEXT NOT NULL DEFAULT '',
    rule_id     TEXT,
    action      TEXT NOT NULL DEFAULT '',
    urgency     TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS reports (
    report_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    report_type TEXT NOT NULL CHECK (report_type IN ('pdf', 'csv', 'json')),
    file_path   TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    change_id      INTEGER NOT NULL REFERENCES changes(change_id) ON DELETE CASCADE,
    user_id        INTEGER REFERENCES users(user_id) ON DELETE SET NULL,
    predicted_label TEXT,
    corrected_label TEXT NOT NULL,
    comment        TEXT,
    created_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS supplier_profiles (
    profile_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          INTEGER REFERENCES users(user_id) ON DELETE SET NULL,
    experience_years REAL,
    annual_turnover  REAL,
    certificates     TEXT,                    -- JSON list
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_changes_analysis ON changes(analysis_id);
CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_id);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at);
CREATE INDEX IF NOT EXISTS idx_feedback_change ON feedback(change_id);
