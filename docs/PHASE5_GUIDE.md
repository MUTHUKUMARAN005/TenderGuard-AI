# Phase 5 Guide — ML Training & Evaluation

## Goal
Train and evaluate the supervised amendment classifier.
Exit criterion (FRD §9): **reproducible metrics and model.**

## What Phase 5 delivers
- `src/ml/features.py` — `ORIGINAL: … [SEP] AMENDED: …` combination.
- `src/ml/train_model.py` — 4 TF-IDF pipelines + keyword baseline,
  grouped tender split, validation-based selection, test evaluation.
- `src/ml/evaluate_model.py` — metric bundle + keyword baseline.
- `src/ml/predict.py` — single/batch inference with confidence and
  low-confidence review flags (FR-13/14).
- `scripts/train_model.py` — CLI entry point.
- `tests/test_phase5_ml.py` — 6 tests.

> Note: modules live in `src/ml/` (Phase 1 architecture).

## Run
```powershell
cd TenderGuard_AI
.\.venv\Scripts\Activate.ps1
python scripts/train_model.py
pytest tests/ -v
```

## Expected output
- Console: per-model validation macro F1, selected model, test macro F1.
- `models/best_model.joblib` — trained pipeline.
- `models/metrics.json` — full actual results (per-class F1,
  confusion matrix, baseline comparison, split sizes, provenance note).

## Method (FR-11/12)
- Grouped split by `tender_id`: 70 tenders → ~56 train / ~7 val /
  ~7 test groups. No tender leaks across splits (asserted in code).
- TF-IDF (word 1–2 grams + char_wb 3–5 grams) fitted **inside** each
  pipeline — no leakage.
- Selection by validation macro F1; test set touched once.
- ⚠️ Bundled data is **synthetic** — metrics describe synthetic-data
  performance only. Real-data evaluation is reported separately when
  genuine annotated data is collected (FRD §8.2).

## Compatibility
- Phase 6+ consumes `predict_single` / `predict_batch` and
  `models/metrics.json` (version + metrics for the UI).
- No changes to Phase 1–4 files.
