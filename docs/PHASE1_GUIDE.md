# Phase 1 Guide — Project Initialization

## Goal
Create a professional, modular Python repository with a runnable Streamlit
shell. Exit criterion (FRD §9): **the app launches locally.**

## What Phase 1 delivers
- Folder layout: `src/`, `data/`, `models/`, `database/`, `reports/`,
  `tests/`, `docs/` (see README §3).
- `config.py` — single source of truth for paths (pathlib), the 7-category
  taxonomy, impact priorities, analysis modes and input limits.
- `app.py` — Streamlit homepage with title, description and sidebar
  navigation (Home / Categories / Roadmap / System Status / Help).
- `requirements.txt` — pinned dependencies.
- `tests/test_phase1_smoke.py` — automated smoke tests.
- `.gitignore`, `README.md`.

## Setup (Windows + VS Code)
See README §4 for the full step-by-step. Short version:

```powershell
cd TenderGuard_AI
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Expected output
- Terminal shows a Streamlit URL (usually `http://localhost:8501`).
- Browser shows the TenderGuard AI homepage; sidebar navigation works.
- **System Status** page shows ✅ for Python, dependencies and folders.

## Testing
```powershell
pytest tests/ -v
```
All 7 smoke tests must pass.

## Compatibility notes for later phases
- Later phases add modules under `src/` and new Streamlit pages in `app.py`
  without changing `config.py` constants (only extending them).
- `config.DATABASE_PATH` and `config.MODEL_PATH` are reserved now so
  Phases 5 and 7 can use stable paths.
- Do not rename `CHANGE_CATEGORIES` entries — training data, model labels
  and UI all depend on these exact strings.
