# Phase 2 Guide — Dataset Collection & Preprocessing

## Goal
Create a validated, supervised dataset for tender amendment
classification. Exit criterion (FRD §9): **labelled data passes validation.**

## What Phase 2 delivers
- `src/ml/dataset_schema.py` — canonical schema + validator (FR-10).
- `src/ml/preprocessing.py` — missing/invalid/duplicate handling and
  value-preserving text normalization (FR-04 principles).
- `src/ml/synthetic_generator.py` — 700 synthetic demonstration records
  (100 per category, 70 tender groups), all labelled `synthetic`.
- `scripts/generate_synthetic_dataset.py` — end-to-end generation +
  preprocessing + validation + save.
- `scripts/validate_dataset.py` — validation + Plotly distribution charts.
- `data/training/annotation_template.csv` — template for real collection.
- `docs/DATASET_GUIDE.md` — Indian portal collection guide.

## Run
```powershell
cd TenderGuard_AI
.\.venv\Scripts\Activate.ps1
python scripts/generate_synthetic_dataset.py
python scripts/validate_dataset.py
pytest tests/ -v
```

## Expected output
- `data/training/synthetic_raw.csv` — 700 raw synthetic rows.
- `data/processed/tender_amendments.csv` — 700 cleaned, validated rows.
- `reports/category_distribution.html`, `reports/data_origin.html`,
  `reports/text_length.html` — Plotly charts.
- Console: `Validation: PASSED`, 100 samples per category, 70 tenders.

## Testing
`tests/test_phase2_dataset.py` verifies: 700 rows / 100 per category,
all-synthetic labelling, determinism (same seed → same output),
normalization preserves numbers/dates/negations/money, duplicates and
invalid labels are dropped with counts, validator catches bad data.

## Compatibility
- `config.py` gained dataset path constants only; Phase 1 behaviour
  unchanged (Phase 1 tests still pass).
- Phase 5 will consume `data/processed/tender_amendments.csv` and split
  by `tender_id` (grouped) — tender IDs are preserved end-to-end.
