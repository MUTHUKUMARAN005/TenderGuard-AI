# Phase 8 Guide — Professional Streamlit Frontend

## Goal
Enterprise-style UI wiring Phases 3–7 together.
Exit criterion (FRD §9): **end-to-end user flow works.**

## What Phase 8 delivers
- `app.py` — 12 pages: Home Dashboard, Upload, Comparison, AI Results,
  Impact, Supplier Profile, Model Performance, History, Feedback,
  About, System Status, Help.
- `src/utils/ui_helpers.py` — word-level diff highlighting, KPIs,
  filters, DataFrame export (pure, unit-tested).
- Custom CSS: KPI cards, priority badges, evidence boxes, diff marks.

## Features
- KPI cards (total / Critical / High / Critical+High / review) +
  Plotly category & priority charts — all computed live.
- Side-by-side original/amended with word-level `<mark>` highlighting
  and page references.
- Filters by category, priority, review flag.
- Confidence bars; model metrics page (per-class F1, confusion matrix,
  baseline comparison) with synthetic-data disclaimer.
- Supplier profile form → personalised warnings on re-analysis.
- History (view/delete) + feedback (corrections saved to SQLite).
- CSV/JSON downloads; loading spinners; empty states; error messages.
- Privacy: uploads processed in memory via `extract_from_bytes`;
  nothing persisted unless "Save to history" is ticked.

## Run
```powershell
cd TenderGuard_AI
.\.venv\Scripts\Activate.ps1
streamlit run app.py
pytest tests/ -v
```

## Expected output
- Home shows KPI cards + charts after loading fixtures or uploading.
- Upload → Comparison → Results → Impact flow completes with real
  model output (fixture: 5 changes, deadline Medium, EMD High…).

## Compatibility
- No backend changes. Phase 9 adds PDF export to the Impact page.
