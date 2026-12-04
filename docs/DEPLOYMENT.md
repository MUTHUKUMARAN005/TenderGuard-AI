# TenderGuard AI — Deployment Guide (Phase 11)

This guide covers **local** and **optional cloud** deployment of TenderGuard
AI. It assumes the codebase is already set up (Phases 1–10 complete, tests
passing). The application is **software-only and requires no paid AI API** —
all classification runs locally with scikit-learn.

> **Confidential documents:** the default and recommended deployment for real
> tender PDFs is **local** (your machine or an internal server). Do **not**
> upload private tender documents to any third-party host unless you control
> it and have the authority to do so.

---

## 1. Prerequisites

- Python **3.10+** (3.11 / 3.12 recommended). The trained model was produced
  with scikit-learn 1.5.2; match that version in `requirements.txt` for the
  safest portability.
- `pip` and (optionally) a virtual environment.
- For Docker: Docker Engine 20.10+.
- For Streamlit Community Cloud: a free account and a GitHub repository.
- The trained model `models/best_model.joblib` and the synthetic dataset are
  committed, so the app loads immediately. To retrain from scratch:

  ```bash
  python scripts/train_model.py
  ```

---

## 2. Windows + VS Code (local development)

1. Open the project folder in VS Code.
2. Open a **PowerShell** terminal in the folder.
3. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If activation is blocked, run once:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
   Then in VS Code select the interpreter `.venv\Scripts\python.exe`
   (*Command Palette → Python: Select Interpreter*).
4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. (Optional) Train / verify the model:

   ```powershell
   python scripts/train_model.py
   pytest tests/ -v
   ```
6. Run:

   ```powershell
   streamlit run app.py
   ```

   Open <http://localhost:8501>.

---

## 3. Local Streamlit execution (Linux / macOS / WSL)

```bash
cd TenderGuard_AI
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py --server.port 8501
```

The app processes uploads **in memory**; nothing is written to disk unless you
explicitly tick *Save to history* (only metadata + results are stored in an
SQLite file — never the PDF bytes).

---

## 4. Streamlit Community Cloud

1. Push the repository to GitHub (see the *“No secrets in Git”* section).
2. Go to <https://share.streamlit.io>, sign in with GitHub, and **New app**.
3. Select the repository, branch and **`app.py`** as the entry point.
4. Python version: choose **3.12** (matches the Docker image and pinned deps).
5. Click **Deploy**. Streamlit Cloud installs `requirements.txt`, then runs
   `streamlit run app.py`. The committed `models/best_model.joblib` loads
   automatically.
6. If you ever need to retrain inside the cloud build, add a **`setup.sh`**
   with `python scripts/train_model.py` — but this is optional because the
   model is committed.

> ⚠️ **SQLite on Streamlit Community Cloud is ephemeral.** The container
> filesystem is reset on each redeploy / periodically, so saved history and
> feedback do **not** persist. Use cloud deployments for **demonstration and
> public/synthetic data only**; run the app **locally** for persistent
> history and for any confidential tender documents.

---

## 5. Docker deployment

Build and run:

```bash
# From the project root (where the Dockerfile lives)
docker build -t tenderguard-ai .
docker run -p 8501:8501 tenderguard-ai
```

Then open <http://localhost:8501>. The image:

- Installs the pinned dependencies.
- Runs as a non-root `appuser`.
- Starts Streamlit on `0.0.0.0:8501`.
- Retrains the model automatically only if `models/best_model.joblib` is
  missing (e.g. you built without the committed model).

Persisting history across container restarts (optional):

```bash
docker run -p 8501:8501 -v tg_db:/app/database tenderguard-ai
```

Mounting `database/` keeps `tender_guard.db` on a named volume. (Do **not**
mount confidential PDFs into a shared/cloud volume.)

docker-compose (optional `docker-compose.yml`):

```yaml
services:
  web:
    build: .
    ports: ["8501:8501"]
    volumes:
      - tg_db:/app/database
volumes:
  tg_db:
```

---

## 6. No secrets / no private data in Git

- `.gitignore` excludes `.streamlit/secrets.toml`, `database/*.db`,
  `.venv/`, and uploaded/temp files. **Never** commit:
  - passwords or API keys,
  - `tender_guard.db` or any user history,
  - real (non-synthetic) tender PDFs you are not authorised to share.
- The committed `models/best_model.joblib` and `data/**` files are
  **synthetic demonstration artifacts** with no private content.
- This project requires **no API keys at all** — there is nothing to leak.

---

## 7. SQLite persistence — limitations

- **Local / Docker-with-volume:** fully persistent. Suitable for real use.
- **Streamlit Community Cloud / ephemeral containers:** the filesystem is
  not durable; saved analyses, feedback and profiles are lost on redeploy.
  History features are still available during a session but will not survive
  a restart.
- **Concurrency:** `DatabaseManager` uses a single connection (per-process).
  It is correct for single-user/local and small team use. For multi-user
  production, migrate to PostgreSQL (the schema is plain SQL and can be
  ported) or run behind a single worker.
- **Scale:** SQLite handles thousands of rows comfortably; it is not meant
  for high-concurrency writes.

---

## 8. Troubleshooting

### Dependency errors
- **Symptom:** `ModuleNotFoundError` or version conflicts.
- **Fix:** recreate the environment with the pinned file:
  ```bash
  python -m venv .venv && source .venv/bin/activate
  pip install --upgrade pip && pip install -r requirements.txt
  ```
- On Apple Silicon / older Linux, if `scikit-learn` or `numpy` wheels fail,
  upgrade pip (`pip install -U pip`) and retry; use Python 3.12.

### Missing trained model
- **Symptom:** predictions all show category *Other Change* and every change
  is flagged for review; a message says no model is loaded.
- **Fix:** train it:
  ```bash
  python scripts/train_model.py
  ```
  The app **degrades gracefully** without a model (comparison + impact rules
  still run; the model is only used for category classification).
- If a committed model fails to unpickle on a different Python version,
  retraining (or rebuilding the Docker image) regenerates a compatible one.

### PDF extraction issues
- **Corrupt / non-PDF:** the app raises a clear error and does not crash.
  Re-export the tender as a standard text-based PDF.
- **Scanned PDFs:** little or no text is extracted. Two options:
  1. Use the *Use OCR* option (install `pytesseract` + `pdf2image` and the
     Tesseract / poppler system binaries), or
  2. Paste/type the clause text manually if OCR is unavailable.
  The app never silently drops text — low-text pages are flagged as warnings.
- **Wrong page numbers:** caused by cover pages or unusual layouts in the
  source PDF. Page references are derived from extraction order and are
  advisory; always verify against the official document.

### Memory limitations
- **Symptom:** slow startup or `MemoryError` on very large tenders.
- **Fixes:**
  - Keep uploads under the configured limits (`MAX_FILE_SIZE_MB = 25`,
    `MAX_PAGES_PER_DOCUMENT = 200` in `config.py`); larger files are rejected.
  - For Docker, raise the container memory limit (`docker run --memory=2g …`).
  - The ML pipeline is in-memory and CPU-only; it does not need a GPU.
  - If the browser tab is slow, reduce the number of changes shown via the
    page filters.

### Streamlit won't start / port in use
- Change the port: `streamlit run app.py --server.port 8502`.
- Ensure no other service is using 8501, or stop the previous process.

### Docker build is slow
- Training runs only if the model is missing; the committed model keeps the
  build fast. For a fully offline build, keep `models/` and `data/` committed
  (they already are).

---

## 9. Verification after deploy

```bash
pytest tests/ -v            # 104 tests
python scripts/run_pipeline_demo.py        # end-to-end on fixtures
python scripts/evaluate_integration.py     # writes reports/integration_metrics.json
streamlit run app.py        # manual smoke test in the browser
```

The core application remains fully functional with **no paid AI APIs**,
no external network calls for inference, and no hardware/IoT dependencies.
