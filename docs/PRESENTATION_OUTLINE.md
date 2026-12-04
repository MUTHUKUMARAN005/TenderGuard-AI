# TenderGuard AI — 15‑Slide Presentation Outline

Title: **TenderGuard AI: Intelligent Tender Amendment Classification and
Business Impact Detection Using NLP & ML**

> Each slide lists the **title, key bullets, and the diagram/visual** to show.
> Distinguish implemented (✅) from proposed (🔜) features.

---

### Slide 1 — Title & Team
- Project title, subtitle,Guide "Final‑Year Engineering Project".
- Problem in one line: suppliers miss critical tender amendments.
- Visual: project logo / TenderGuard shield.

### Slide 2 — Problem Statement
- Tenders are long PDFs; amendments/corrigenda are frequent.
- Manual comparison is slow, opaque, high‑risk (disqualification).
- Visual: side‑by‑side PDF screenshot with a highlighted clause.

### Slide 3 — Objectives & Scope
- 12 objectives (O1–O12) — all ✅ implemented.
- In scope: comparison, 7‑class ML, impact rules, reports.
- Out of scope (🔜): real‑data eval, transformers, multi‑tenant cloud.

### Slide 4 — Literature & Background
- TF‑IDF, cosine similarity, Logistic Regression, Naive Bayes, SVM, RF.
- IR and ML foundations (Salton & Buckley 1988; scikit‑learn 2011).
- Domain: Indian e‑procurement (CPPP, GeM, TN e‑Procurement).

### Slide 5 — Proposed System & Architecture
- Pipeline diagram (Mermaid flowchart from report §10).
- Single integration point `run_pipeline()`.
- Visual: `flowchart TD` architecture slide.

### Slide 6 — PDF Processing & Comparison
- Extraction with scan/header detection; clause alignment.
- Two modes: Revised Tender vs Standalone Corrigendum (FR‑08: no false removals).
- Visual: clause‑matching diagram (clause‑ID + TF‑IDF greedy).

### Slide 7 — Machine Learning Model
- Features: TF‑IDF word + char‑`wb` union; `ORIGINAL [SEP] AMENDED`.
- 4 candidates + keyword baseline; selected by validation macro‑F1.
- **Result:** LR selected (validation macro‑F1 1.00 synthetic).
- Visual: model‑selection table.

### Slide 8 — Business Impact & Explainability
- Rule‑based priority (Critical/High/Medium/Low) with IDs
  (`DL-SHORTEN`, `FIN-UP`, `EL-EXP-UP`, `DOC-NEW-REQ`).
- Per‑prediction explanation via `coef × tfidf` terms.
- Visual: sample explanation terms (emd→Financial, bids/hours→Deadline).

### Slide 9 — Dataset
- 700 synthetic rows (7×100), 70 tenders × 10 amendments.
- Honest labelling (`data_origin=synthetic`); validator rejects fakery.
- Visual: category‑distribution chart (reports/category_distribution.html).

### Slide 10 — Database & Security
- SQLite schema (8 tables), parameterised queries, PBKDF2 auth, cascades.
- Privacy: metadata only, no PDF bytes; uploads in memory.
- Visual: ER diagram (report §17).

### Slide 11 — User Interface
- 12 Streamlit pages; live KPIs, diff view, filters, profile, reports.
- Visual: Home Dashboard screenshot + Comparison diff screenshot.

### Slide 12 — Testing & Evaluation
- 104 automated tests (Phases 1–10).
- **Separate measurement:** change detection 4/4 recovered, 0 spurious;
  classification accuracy/macro‑F1 1.00, important‑change recall 1.00,
  false alerts 0 (synthetic, 140 test rows / 14 tenders).
- Visual: test pyramid / metrics table.

### Slide 13 — Deployment
- Local (default for confidential docs), Docker, Streamlit Community Cloud.
- No paid AI APIs; CPU‑only.
- Visual: Dockerfile snippet + deployment options.

### Slide 14 — Advantages, Limitations, Future Work
- Advantages: local, explainable, honest, secure, tested.
- Limitations: synthetic‑trained; English; single‑user SQLite.
- 🔜 Future: real‑data eval, transformers, Indic OCR, REST API, PostgreSQL.

### Slide 15 — Conclusion & Demo
- Complete, explainable, privacy‑preserving pipeline; well‑tested.
- Live demo: Upload → Compare → Results → Impact → Download PDF.
- Q&A / References.

---

**Demo tip:** run `python scripts/run_pipeline_demo.py` then show the Streamlit
app on the bundled fixtures (Home → "Run demonstration analysis").
