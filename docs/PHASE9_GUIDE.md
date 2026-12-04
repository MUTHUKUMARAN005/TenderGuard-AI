# Phase 9 Guide — Explainable AI & Automated Reports

## Goal (FRD §9)
Make every prediction understandable and produce downloadable
professional reports (PDF / CSV / JSON) from real analysis results,
with a clear decision-support disclaimer.

## Modules
- `src/reporting/explainability.py`
  - `explain_prediction(original, amended, ...)` — per-change explanation.
  - **Linear models (selected model = Logistic Regression):** true
    per-instance contribution = `coef × tfidf_value`, top words shown.
  - **Non-linear models (e.g. Random Forest):** `feature_importances_`
    reported and explicitly labelled **global** (model-wide, not this
    prediction) so the two are never conflated.
  - `explain_batch(pairs)` explains many at once (loads model once).
- `src/reporting/report_generator.py`
  - `build_report_bundle(analysis, explanations)` — normalised, the
    single source for all three formats.
  - `generate_pdf_report` (ReportLab): title, tender info, executive
    summary, change-comparison table, impact assessment, recommendations,
    limitations, disclaimer + page footer.
  - `generate_csv_report`, `generate_json_report`, `generate_reports`
    (all three at once).
  - `ReportInput.from_analysis(session_dict)` bridges the UI structure.

## Report contents (FRD display list)
Predicted category · important words/phrases · original & amended text ·
source page numbers · confidence · business-risk reasoning ·
suggested actions · review warnings. Plus explainability terms and,
where supplied, supplier-profile checks.

## Integration
- **AI Classification Results** page: "Why this prediction?" expanders
  show each change's top contributing terms.  `explain_batch` is wrapped
  in try/except so a missing model degrades gracefully.
- **Business Impact Analysis** page: "Generate PDF report" button builds
  a PDF (with explainability) in a temp dir and offers it as a download;
  CSV/JSON downloads retained.
- All reports are generated only from the live `last_analysis` object.

## Honesty rules (unchanged from Phases 2–7)
- No fabricated scores. Metrics come from `metrics.json`; model trained
  on clearly-labelled synthetic data.
- Disclaimer appears in every PDF and on the download UI.

## Run
```powershell
cd TenderGuard_AI
.\.venv\Scripts\Activate.ps1
python scripts/demo_explainability.py   # fixtures -> reports/*.pdf|csv|json
pytest tests/ -v                        # 77 passed
streamlit run app.py
```

## Tests (8 new)
`tests/test_phase9_reports.py` — per-prediction terms, batch, Random
Forest global fallback, bundle counts, JSON/CSV/PDF generation, all
three together, explanations embedded in report.
