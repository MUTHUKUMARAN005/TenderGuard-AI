# Phase 10 Guide — Full System Integration & Testing

## Goal (FRD §9 / Phase 10)
Wire every phase into one deterministic pipeline and prove it with an
automated, executed test suite covering all required scenarios plus
performance, file validation, SQL-injection / DB security, and a
**separate** measurement of change detection vs ML classification on
held-out data.

## Single integration point
`src/integration/pipeline.py`
- `run_pipeline(original_bytes, amended_bytes, mode, …) -> AnalysisResult`
  drives: extract → preprocess → compare → classify → impact →
  explain → report-ready result. Used by the Streamlit app, the CLI
  demos and the tests, so all callers share identical behaviour.
- `run_pipeline_on_paths(...)` — file-based convenience.
- `validate_supplier_profile(...)` — normalises/sanitises profile input
  (rejects non-numeric/negative; treats zero as "unknown", never a pass).
- `AnalysisResult.to_report_dict()` feeds the Phase 9 report generator.

`src/integration/evaluation.py`
- `evaluate_classification(...)` — accuracy / macro-F1 / per-class on the
  **grouped held-out test split** + `important_change_recall` +
  `false_alerts_per_tender`.
- `evaluate_change_detection(...)` — measures Phase 4 recovery of
  modified/added/removed clauses **without** any ML, isolating detection
  from classification as required.

## Integration fixes made in Phase 10
- `app.py` `_run_analysis` / `_load_fixtures` now call `run_pipeline`
  (was re-implementing the pipeline inline) — one code path, no drift.
- Supplier profile is now carried into `last_analysis` so the Phase 9 PDF
  report reflects it (previously dropped).

## Tested scenarios (27 tests, all executed and passing)
`tests/test_phase10_integration.py`:
identical docs · deadline change · eligibility change · new certificate
requirement · financial change · multiple amendments · formatting-only
suppression · standalone corrigendum (FR-08: 0 removals) · corrupted PDF
· scanned PDF · missing model (graceful fallback) · low-confidence
(review flag) · empty docs · invalid supplier profile · performance
bound · result shape · uploads never persisted · SQL injection safe ·
invalid feedback label rejected · auth + ownership + cascade delete ·
consent flag recorded · change detection measured separately ·
classification on held-out data.

Full suite: **104 tests pass** (Phases 1–10).

## Measured results (real, on synthetic held-out data)
- Change detection: 4/4 recovered, 0 spurious, unchanged pair handled.
- Classification (140 test rows / 14 tenders, grouped split):
  accuracy **1.0**, macro-F1 **1.0**, important-change recall **1.0**,
  false alerts per tender **0**. Reported with `data_origin =
  synthetic_demonstration` — not claimed as real-world performance.

## Run
```powershell
cd TenderGuard_AI
.\.venv\Scripts\Activate.ps1
python scripts/run_pipeline_demo.py        # end-to-end on fixtures
python scripts/evaluate_integration.py     # writes reports/integration_metrics.json
pytest tests/ -v                           # 104 passed
streamlit run app.py
```

## Honesty rules preserved
- No fabricated scores; every metric is computed from real predictions.
- Synthetic provenance is explicit in `metrics.json` and integration report.
- Uploaded bytes are never written to disk (in-memory extraction, temp
  file deleted); no PDF blobs in the database.
- All DB queries are parameterised; SQL injection attempts are stored
  literally and never executed.
