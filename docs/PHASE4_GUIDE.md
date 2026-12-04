# Phase 4 Guide — Intelligent Comparison Engine

## Goal
Detect added / removed / modified clauses between tender documents.
Exit criterion (FRD §9): **alignment and omission tests pass.**

## What Phase 4 delivers
- `src/comparison/document_comparator.py` — clause-unit construction,
  clause-ID matching, TF-IDF cosine greedy matching, Difflib
  sentence-level diff, formatting-only suppression, date/amount
  extraction, review flags, both analysis modes.
- `scripts/demo_comparison.py` — runs both modes on the fixtures.
- `tests/test_phase4_comparison.py` — 9 tests.

> Note: the engine lives in `src/comparison/document_comparator.py`
> (Phase 1 architecture) rather than flat `src/`.

## Run
```powershell
cd TenderGuard_AI
.\.venv\Scripts\Activate.ps1
python scripts/generate_fixture_pdfs.py   # if fixtures missing
python scripts/demo_comparison.py
pytest tests/ -v
```

## Expected output
- **Revised mode:** ≥3 modified clauses — deadline (`15-01-2026` →
  `30-01-2026`), EMD (`Rs. 50,000/-` → `Rs. 1,00,000/-`), eligibility
  (3 → 5 years), documents (optional → mandatory).
- **Corrigendum mode:** the 2 explicitly amended clauses only;
  `removed = 0`, unmentioned originals counted separately (FR-08).
- Identical documents → 0 changes (FR-07).

## How matching works
1. Clause-ID pairs (same `Clause X.Y`) — score 1.0 if identical.
2. Greedy TF-IDF cosine matching above 0.30 for the rest.
3. Pairs below 0.60 are flagged `review_required` (FR-09).
4. Formatting-only diffs are counted separately, never reported as
   substantive changes.

## Compatibility
- Consumes Phase 3 `PreprocessedDocument`; produces `ChangeRecord`
  lists consumed by Phase 5 (classification) and Phase 6 (impact).
- Thresholds live in `config.py` (`SIMILARITY_MATCH_THRESHOLD`,
  `REVIEW_SCORE_THRESHOLD`, `AMBIGUITY_MARGIN`).
