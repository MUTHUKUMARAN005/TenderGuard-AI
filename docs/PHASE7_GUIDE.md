# Phase 7 Guide — SQLite Database Management

## Goal
Persist analyses, changes, impacts, reports and feedback.
Exit criterion (FRD §9): **save/reload/delete tests pass.**

## What Phase 7 delivers
- `database/schema.sql` — 8 tables (users, tender_documents, analyses,
  changes, impact_assessments, reports, feedback, supplier_profiles).
- `src/database/db_manager.py` — `DatabaseManager` with parameterized
  queries, transactions + rollback, optional PBKDF2 auth, ownership
  checks, consent-gated saving, cascading deletion, feedback storage.
- `scripts/demo_database.py` — save → reload → feedback → auth →
  delete on a throwaway `database/demo.db`.
- `tests/test_phase7_database.py` — 7 tests (isolated temp DB).

> Note: the manager lives in `src/database/` (Phase 1 architecture);
> `database/` holds the schema + `.db` files.

## ER diagram
```
users ──< analyses >── tender_documents (original / amended)
analyses ──< changes >── impact_assessments (1:1)
changes ──< feedback
analyses ──< reports
users ──< supplier_profiles
```
All child tables use `ON DELETE CASCADE` (analyses deletion removes
changes, impacts, feedback, reports).

## Privacy & security
- Uploaded PDF **bytes are never stored** — only filename, role,
  page count, size, extraction status.
- Analyses persist only with `consent_to_save=1`.
- Passwords: PBKDF2-HMAC-SHA256, 200k iterations, per-user salt.
- Ownership enforced when `user_id` is supplied; local mode
  (`user_id=None`) is unrestricted single-user.

## Run
```powershell
cd TenderGuard_AI
.\.venv\Scripts\Activate.ps1
python scripts/demo_database.py
pytest tests/ -v
```

## Expected output
- Demo: analysis saved (5 changes), reloaded, feedback stored,
  auth create/login/wrong-password OK, deletion leaves 0 history rows.
- 64 tests pass overall.

## Compatibility
- `save_pipeline_result()` integrates Phase 4 `ComparisonResult` +
  Phase 6 `ImpactRecord`s directly.
- Phase 8 (frontend) calls `list_analyses` / `get_analysis` /
  `add_feedback`; Phase 9 registers exports via `add_report`.
