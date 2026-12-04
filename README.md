# 🛡️ TenderGuard AI

**Intelligent Tender Amendment Classification and Business Impact Detection
Using Natural Language Processing and Machine Learning**

TenderGuard AI is a software-only, final-year engineering project that
compares an original tender PDF with a revised tender or a standalone
corrigendum, detects what changed, classifies each change with a trained
supervised ML model, and recommends business actions to suppliers — with
traceable original/revised evidence for every prediction.

> ⚠️ **Decision-support tool:** TenderGuard AI assists review. Official
> tender documents remain authoritative; a human reviewer must confirm
> deadlines, eligibility and procurement obligations.

---

## 1. Features (target system)

- Upload **original + amended** tender PDFs (revised-tender or
  standalone-corrigendum mode).
- Page-wise text extraction with source references and warnings.
- Clause alignment using **Difflib + TF-IDF cosine similarity**.
- Supervised classification into **7 change categories** (TF-IDF +
  Scikit-learn: Logistic Regression, Naive Bayes, SVM, Random Forest,
  keyword baseline).
- **Business-impact rules** → Critical / High / Medium / Low priority +
  recommended actions.
- **Explainable predictions**: side-by-side evidence, page numbers,
  confidence (where supported), rule rationale.
- **SQLite** history, user corrections/feedback, **PDF / CSV / JSON** exports.
- No mandatory paid AI APIs. No hardware, IoT or sensors.

### Change categories

| # | Category |
|---|----------|
| 1 | Deadline Change |
| 2 | Document Requirement Change |
| 3 | Eligibility Change |
| 4 | Financial Change |
| 5 | Technical Specification Change |
| 6 | Contract Condition Change |
| 7 | Other Change |

---

## 2. Tech stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.10+ (3.11/3.12 recommended) |
| UI | Streamlit, Plotly |
| ML / NLP | Scikit-learn, TF-IDF, joblib |
| PDF | pypdf |
| Diff | Difflib (stdlib) |
| Data | Pandas, NumPy |
| Storage | SQLite (stdlib `sqlite3`) |
| Reports | ReportLab (PDF), CSV, JSON |
| Tests | pytest |

---

## 3. Project structure

```
TenderGuard_AI/
├── app.py                  # Streamlit entry point (Phases 1 + 8)
├── config.py               # Central config — pathlib paths, taxonomy, limits
├── requirements.txt        # Final pinned dependencies
├── .gitignore              # Excludes venv, DB, secrets — never private data
├── .streamlit/
│   └── config.toml         # Headless/server deployment settings (safe to commit)
├── Dockerfile              # Container image (python:3.12-slim, non-root)
├── .dockerignore
├── docker-entrypoint.sh    # Starts Streamlit; trains model if missing
├── README.md               # This file
├── src/
│   ├── integration/          # Phase 10: single end-to-end pipeline + evaluation
│   ├── document_processing/  # Phase 3: PDF extraction & preprocessing
│   ├── comparison/           # Phase 4: clause alignment & diff
│   ├── ml/                   # Phase 5: training & inference
│   ├── impact/               # Phase 6: priority rules & actions
│   ├── database/             # Phase 7: SQLite schema & CRUD
│   ├── reporting/            # Phase 9: PDF/CSV/JSON exports + explainability
│   └── utils/                # Shared helpers
├── data/
│   ├── raw/                  # Demonstration fixture PDFs (committed)
│   ├── processed/            # Aligned changes / dataset (committed)
│   └── training/             # Labelled training dataset (CSV, committed)
├── models/                   # best_model.joblib, metrics.json (committed)
├── database/                 # tender_guard.db (SQLite; gitignored)
├── reports/                  # Generated reports (gitignored)
├── tests/                    # pytest suite (104 tests)
└── docs/                     # Phase guides, DEPLOYMENT.md & academic docs
```

---

## 4. Setup — Windows + VS Code (Phase 1)

### Prerequisites

- Python 3.10 or newer — download from <https://www.python.org/downloads/>
  and tick **“Add python.exe to PATH”** during installation.
- VS Code — <https://code.visualstudio.com/>
- Git (optional, for version control).

### Step-by-step

1. **Open a terminal** (PowerShell) and go to the project folder:

   ```powershell
   cd path\to\TenderGuard_AI
   ```

2. **Create a virtual environment:**

   ```powershell
   py -m venv .venv
   ```

3. **Activate it** (PowerShell):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   > If PowerShell blocks activation, run once:
   > `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
   > then retry. In VS Code, select the interpreter
   > `.venv\Scripts\python.exe` via *Command Palette → Python: Select Interpreter*.

4. **Upgrade pip and install dependencies:**

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. **Run the application:**

   ```powershell
   streamlit run app.py
   ```

6. **Open the browser** at the URL printed in the terminal
   (usually <http://localhost:8501>). You should see the TenderGuard AI
   homepage with the sidebar navigation.

### Verify installation

```powershell
python --version
pip list | findstr streamlit
pytest tests/ -v
```

Expected: Python 3.10+, Streamlit listed, and all smoke tests passing.

### Linux / macOS equivalent

```bash
cd TenderGuard_AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

---

## 5. Running tests

```bash
pytest tests/ -v
```

Phase 1 includes smoke tests that verify the config, taxonomy, directory
layout and Streamlit entry point import cleanly.

---

## 6. Development roadmap

| Phase | Deliverable | Status |
|-------|-------------|--------|
| 1 | Initialization — modular repo, config, dependencies, Streamlit shell | ✅ Current |
| 2 | Dataset — annotation schema, provenance, validation | ✅ Done |
| 3 | PDF processing — extraction, cleaning, page refs, warnings | ✅ Done |
| 4 | Comparison — full-revision & corrigendum modes | ✅ Done |
| 5 | ML training — pipelines, baseline, grouped evaluation, artifacts | ✅ Done |
| 6 | Impact analysis — rules, rationale, suggested actions | ✅ Done |
| 7 | Database — SQLite schema, consent, CRUD, feedback | ✅ Done |
| 8 | Frontend — upload, results, filters, profile, metrics/history | ✅ Done |
| 9 | Explainability & reports — evidence, PDF/CSV/JSON exports | ✅ Done |
| 10 | Integration — automated testing and evaluation | ✅ Done |
| 11 | Deployment — local setup guide; optional Docker/cloud | ✅ Done |
| 12 | Documentation — academic report, architecture, viva and demo | ✅ Done |

---

## 7. Deployment

Full, copy-pasteable instructions are in **[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)**.
Summary of the four supported paths:

1. **Windows + VS Code (local)** — `py -m venv .venv`, activate,
   `pip install -r requirements.txt`, `streamlit run app.py` (see §4).
2. **Local Streamlit** — same steps on Linux/macOS/WSL; runs entirely on
   your machine. **This is the recommended mode for confidential tender
   documents.**
3. **Streamlit Community Cloud** — push to GitHub, deploy `app.py`; the
   committed `models/best_model.joblib` loads automatically. Note: the
   cloud filesystem is **ephemeral**, so SQLite history does not persist
   (see below).
4. **Docker** — `docker build -t tenderguard-ai .` then
   `docker run -p 8501:8501 tenderguard-ai`.

**No paid AI APIs.** All classification runs locally with scikit-learn; the
app makes no external network calls for inference and needs no GPU.

**SQLite persistence limits:** local and Docker-with-volume are fully
persistent. Streamlit Community Cloud and ephemeral containers reset the
filesystem, so saved history/feedback are lost on redeploy — use cloud only
for demos/public/synthetic data, and local/Docker for real, persistent use.

**No secrets in Git:** `.gitignore` excludes `.streamlit/secrets.toml`,
`database/*.db`, `.venv/` and uploads. The committed model, dataset and
fixtures are synthetic demonstration artifacts with no private content. This
project requires no API keys at all.

---

## 8. Data honesty & limitations

- **Demonstration data** (synthetic fixtures for development/testing) is
  always labelled `data_origin = synthetic` and is **never** presented as
  real-world validation.
- Model metrics are reported **only** from actual held-out evaluation on
  grouped tender data — no fabricated accuracy scores.
- Scanned PDFs may need OCR/manual review; complex tables may extract
  imperfectly. Uncertain outputs are flagged for review.
- See `docs/` for phase guides and the Functional Requirements Document
  (`TenderGuard_AI_FRD.pdf`) for the full specification.

---

## 9. License & use

Academic project use. Tender documents belong to their respective issuing
authorities; collect and reuse public tender data only within portal
terms and applicable law.
