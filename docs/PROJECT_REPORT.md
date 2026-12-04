# TenderGuard AI
## Intelligent Tender Amendment Classification and Business Impact Detection Using Natural Language Processing and Machine Learning

**Final-Year Engineering Project Report**

> **Document type:** Academic project report (Phases 1–12)
> **Status:** Implemented and verified (104 automated tests passing)
> **Honesty note:** All evaluation figures in this report were produced by the
> project's own pipeline on its **synthetic demonstration dataset**. They
> measure behaviour on that dataset only and are **not** claimed as
> real-world procurement performance.

---

## 1. Abstract

Public procurement in India has moved to electronic portals (CPPP, GeM,
state e‑Procurement systems), and amendments/corrigenda to tenders are
frequent. A supplier who misses a changed deadline, eligibility threshold,
EMD, or mandatory certificate can be disqualified after committing effort
and cost. Manually comparing an original tender PDF with its revision or
standalone corrigendum is slow, error‑prone, and opaque.

**TenderGuard AI** is a software‑only decision‑support system that ingests
two tender PDFs, extracts and preprocesses their text, aligns clauses,
detects and classifies changes into seven categories with a supervised
model, assesses business impact with transparent rules, explains each
prediction, and generates PDF/CSV/JSON reports. The entire pipeline runs
locally with open‑source libraries (Python, scikit‑learn, Streamlit) and
requires **no paid AI API, GPU, or hardware**.

The system was implemented end‑to‑end and validated with 104 automated
tests. On a held‑out, grouped split of the synthetic dataset, the selected
Logistic Regression classifier achieved a macro‑F1 of 1.0 (synthetic), and
the Phase‑10 integration evaluation confirmed change detection recovers
4/4 seeded edits with zero spurious changes and zero false alerts per
tender. The report distinguishes implemented functionality from proposed
future enhancements throughout.

---

## 2. Introduction

Government and enterprise tenders are published as lengthy PDF documents.
After publication, procuring authorities issue **amendments** (a revised
tender) or **corrigenda** (a standalone notice listing only the clauses
that changed). Suppliers must determine *what changed*, *why it matters*,
and *what to do* before the (possibly shortened) deadline.

Manual review suffers three problems: (a) **volume** — tenders run to
dozens of pages; (b) **opacity** — a change may be buried in clause 12.3;
(c) **risk** — a missed eligibility or document requirement causes
disqualification. TenderGuard AI addresses these with an NLP + ML pipeline
that produces auditable, evidence‑backed change summaries.

The project follows a 12‑phase engineering lifecycle (initialization,
dataset, PDF processing, comparison, ML, impact, database, frontend,
explainability/reports, integration/testing, deployment, documentation),
mirroring a structured final‑year project methodology.

---

## 3. Problem Statement

Given an **original tender document** and either a **revised tender** or a
**standalone corrigendum**, the system must:

1. Detect the clauses that were added, removed, or modified;
2. Classify each change into one of seven amendment categories;
3. Assess its business priority (Critical/High/Medium/Low) with a human‑
   readable rationale;
4. Recommend a concrete action and urgency;
5. Provide the original/revised evidence, source page numbers, model
   confidence, and an explanation of the prediction;
6. Do so **locally and privately**, without uploading documents to third
   parties or calling paid APIs.

Failure modes to avoid: silent text loss from scanned PDFs, mis‑alignment
of clauses, over‑confident or unexplainable predictions, and insecure
storage of uploaded files.

---

## 4. Project Objectives

| # | Objective | Implemented? |
|---|-----------|-------------|
| O1 | Modular, reproducible Python project with pinned dependencies | ✅ |
| O2 | Synthetic yet realistic, honestly‑labelled training dataset | ✅ |
| O3 | Robust PDF text extraction with warnings (not silent drops) | ✅ |
| O4 | Clause‑level comparison for both revision and corrigendum modes | ✅ |
| O5 | Supervised 7‑class classifier with grouped evaluation | ✅ |
| O6 | Transparent, rule‑based business‑impact assessment | ✅ |
| O7 | SQLite history, feedback, and consent‑gated persistence | ✅ |
| O8 | Professional Streamlit UI with live KPIs | ✅ |
| O9 | Explainable predictions + PDF/CSV/JSON reports | ✅ |
| O10 | Full integration testing + separate change‑detection vs classification measurement | ✅ |
| O11 | Local + Docker + Community‑Cloud deployment | ✅ |
| O12 | This academic documentation (viva + presentation) | ✅ |

---

## 5. Scope

**In scope (implemented):**
- Two‑document comparison (original vs revised, or original vs corrigendum).
- Seven‑category classification, impact rules, recommendations.
- In‑memory processing of uploads; optional local SQLite history.
- Explainability and downloadable reports.
- Comprehensive testing and deployment packaging.

**Out of scope (explicitly not implemented):**
- Real‑time monitoring of procurement portals.
- Legal/contractual advisory (the tool is decision‑support only).
- Multi‑tenant cloud accounts with role‑based access control (proposed).
- Transformer/LLM models and Indic‑language OCR (proposed).

---

## 6. Literature Survey

| Area | Key idea | Source (verified) |
|------|----------|-------------------|
| Term weighting | TF‑IDF balances term frequency against rarity | Salton & Buckley, 1988, *IP&M* |
| Information retrieval | Vector space model, cosine similarity | Manning, Raghavan & Schütze, 2008, *IR Book* |
| Logistic Regression | Linear probabilistic classifier, interpretable coefficients | Bishop, 2006; Hastie et al., 2009 |
| Naive Bayes text | Class‑conditional word models | McCallum & Nigam, 1998 |
| Support Vector Machines | Margin‑maximising linear classifier | Cortes & Vapnik, 1995 |
| Random Forests | Bagged decision trees, feature importances | Breiman, 2001 |
| ML tooling | scikit‑learn pipelines | Pedregosa et al., 2011, *JMLR* |
| NLP tooling | Tokenisation, normalisation | Bird, Klein & Loper, 2009 (NLTK) |
| App framework | Streamlit for ML UIs | Streamlit documentation, streamlit.io |
| PDF/Reporting | pypdf, ReportLab | Project documentation |
| Domain | Indian e‑procurement portals | CPPP (eprocure.gov.in), GeM (gem.gov.in), TN e‑Procurement |

These sources are established, verifiable references; no specific
"tender‑amendment" academic paper is cited as prior art because the
project's contribution is an integrated, explainable pipeline rather than a
novel algorithm.

---

## 7. Existing System

Manual tender review typically involves:
- Opening two large PDFs side by side;
- Scrolling to locate changed clauses by memory or Ctrl‑F;
- Re‑reading eligibility, financial, and document clauses;
-Manually noting deadlines and certificates.

**Weaknesses:** time‑consuming, inconsistent, non‑auditable, no impact
prioritisation, no history, and high risk of missing a single critical
edit. Commercial tender‑management tools exist but often require paid
subscriptions/APIs and are not transparent about how they flag changes.

---

## 8. Proposed System

TenderGuard AI replaces manual review with a deterministic, explainable
pipeline:

```
PDF Upload → Text Extraction → Preprocessing → Clause Comparison
           → ML Classification → Business Impact → Explainability
           → (optional) SQLite Storage → Report Generation
```

Design principles carried through all phases:
- **Privacy by default** — uploads processed in memory; bytes never persisted.
- **Explainability** — every prediction shows supporting terms and a rule ID.
- **Honesty** — synthetic data is always labelled; no fabricated metrics.
- **Graceful degradation** — works even without a trained model
  (comparison‑only mode).

---

## 9. Software Requirements

**Functional:**
- Upload original + amended/corrigendum PDFs; choose analysis mode.
- View side‑by‑side diff, category, confidence, priority, action.
- Save/retrieve history; submit feedback corrections; export reports.

**Non‑functional (NFR):**
- Local execution, no external API for inference.
- File limits: 25 MB / 200 pages per document.
- Parameterised DB queries (no SQL injection).
- Clear, user‑facing error messages (no stack traces).

**Minimum hardware:** any machine running Python 3.10+; CPU‑only; ~500 MB
RAM for the model + UI. No GPU required.

---

## 10. System Architecture

The system is a layered, modular Python application. `config.py` is the
single source of paths/taxonomy; each phase is an importable package under
`src/`, and `src/integration` is the single end‑to‑end entry point used by
both the Streamlit UI and the test suite.

```mermaid
flowchart TD
    A[User / Streamlit UI] --> B[src/integration.pipeline.run_pipeline]
    B --> C[document_processing: extract + preprocess]
    C --> D[comparison: align clauses + diff]
    D --> E[ml: classify with trained model]
    E --> F[impact: priority + action rules]
    F --> G[reporting: explain + PDF/CSV/JSON]
    F --> H[(database: SQLite, optional)]
    G --> A
```

---

## 11. Module Description

| Module | Responsibility | Key symbols |
|--------|----------------|-------------|
| `document_processing.pdf_extractor` | Validate + extract PDF, detect scans/headers, typed errors | `ExtractionResult`, `PdfProcessingError` |
| `document_processing.text_preprocessor` | Unicode/whitespace normalisation, paragraph/sentence split, clause & value extraction | `preprocess_document` |
| `comparison.document_comparator` | Clause units, clause‑ID + TF‑IDF matching, diff, modes | `compare_documents`, `ChangeRecord` |
| `ml.features` | Combine original+amended with `[SEP]` | `combine_text` |
| `ml.train_model` | Pipelines, grouped split, validation selection | `train_and_evaluate` |
| `ml.predict` | Inference, confidence, missing‑model error | `predict_single/batch` |
| `ml.evaluate_model` | Metrics + keyword baseline | `evaluate_predictions` |
| `impact.impact_analyzer` | Per‑category priority rules + value parsing | `assess_impact` |
| `impact.recommendation_engine` | End‑to‑end: classify→impact→recommend; supplier profile | `analyze_changes` |
| `database.db_manager` | SQLite CRUD, auth, ownership, cascades | `DatabaseManager` |
| `reporting.explainability` | Per‑prediction (linear) vs global (tree) explanations | `explain_prediction` |
| `reporting.report_generator` | PDF/CSV/JSON from a real analysis | `generate_reports` |
| `integration.pipeline` | Single pipeline + `validate_supplier_profile` | `run_pipeline` |
| `integration.evaluation` | Held‑out change‑detection + classification metrics | `evaluate_classification` |
| `utils.ui_helpers` | Diff HTML, KPIs, filters, DataFrame | `highlight_diff` |

---

## 12. Dataset Collection and Annotation

**Synthetic generator (`ml.synthetic_generator`):** deterministically
produces **700 rows** — 7 categories × 100 samples — organised as **70
tenders × 10 amendments each**. Every row carries
`tender_id, amendment_id, original_text, amended_text, change_category,
source_url, data_origin, annotation_status` and is explicitly marked
`data_origin = synthetic`. Indian procurement vocabulary (EMD, turnover,
corrigendum, GeM/CPPP references) is used for realism.

**Validation (`ml.dataset_schema`, `ml.preprocessing`):** a 10‑point
validator rejects dishonest labelling (e.g. synthetic rows marked real),
drops duplicates/missing, normalises text while preserving numbers, dates,
negations and money.

**Real‑data path (`docs/DATASET_GUIDE.md`):** a collection guide for Indian
portals — CPPP, GeM, Tamil Nadu e‑Procurement — plus an
`annotation_template.csv` with three worked examples for genuine annotation.
Real collection remains a future activity; the classifier is trained on
synthetic data and clearly documented as such.

---

## 13. Machine Learning Algorithms

The feature representation is **TF‑IDF over a FeatureUnion** of a word
unigram‑bigram vectorizer (`min_df=2`) and a character‑`wb` 3–5‑gram
vectorizer. This captures both tokens ("emd", "deadline") and
sub‑token patterns in amounts/dates.

Four candidate linear/ensemble classifiers are trained and **selected by
validation macro‑F1**:
1. **Logistic Regression** (C=10) — *selected*; linear coefficients give
   direct explainability.
2. **Multinomial Naive Bayes** (α=0.1).
3. **Calibrated Linear SVM** (CalibratedClassifierCV, cv=3).
4. **Random Forest** (300 trees).

A transparent **keyword baseline** (hand‑written rules) provides the
reference point ML must beat.

**Why Logistic Regression was selected:** it matches the best validation
macro‑F1, is fast, and — crucially — its coefficients enable per‑prediction
explanations (`coef × tfidf_value`), satisfying the explainability
requirement without a separate explainer library.

---

## 14. Mathematical Model

### 14.1 TF‑IDF
For term $t$ in document $d$ of a corpus of $N$ documents:

$$
\text{tf}(t,d)=\text{frequency of }t\text{ in }d,\qquad
\text{idf}(t)=\log\frac{N}{\text{df}(t)}
$$
$$
\text{tfidf}(t,d)=\text{tf}(t,d)\times \text{idf}(t)
$$

The project uses `sublinear_tf=True` ($\log(1+\text{tf})$) to damp very
frequent terms. The word and char‑`wb` vectorizers are concatenated into one
feature vector $\mathbf{x}\in\mathbb{R}^D$.

### 14.2 Cosine similarity (clause matching)
For clause vectors $\mathbf{a},\mathbf{b}$:

$$
\cos(\mathbf{a},\mathbf{b})=
\frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}
\in[-1,1]
$$

Clause units are paired greedily when $\cos\ge$ `SIMILARITY_MATCH_THRESHOLD`
(0.30); pairs below `REVIEW_SCORE_THRESHOLD` (0.60) are flagged for review.

### 14.3 Logistic Regression
Models the log‑odds as a linear function of features:

$$
P(y=k\mid\mathbf{x})=\frac{e^{\mathbf{w}_k^\top\mathbf{x}+b_k}}
{\sum_j e^{\mathbf{w}_j^\top\mathbf{x}+b_j}}
$$

Parameters are fit by maximum‑likelihood (L2 regularised). For a linear
classifier the **per‑prediction contribution** of feature $i$ to class $k$
is simply $\mathbf{w}_{k,i}\,\mathbf{x}_i$; positive products push the
prediction toward $k$. This is the basis of the explainability module.

### 14.4 Precision, Recall, F1 (per class $c$)
Let TP, FP, FN be true/false positives / false negatives for $c$.

$$
\text{Precision}_c=\frac{TP_c}{TP_c+FP_c},\quad
\text{Recall}_c=\frac{TP_c}{TP_c+FN_c}
$$
$$
F1_c=2\,\frac{\text{Precision}_c\cdot\text{Recall}_c}
{\text{Precision}_c+\text{Recall}_c}
$$

**Macro‑F1** averages per‑class F1 equally (the project's selection
metric), so rare categories are not hidden by large ones.

### 14.5 Business‑impact priority (rule‑based)
Priority is derived from the *direction and magnitude* of extracted values
(e.g. deadline shortening ⇒ Critical; EMD increase ⇒ High) via explicit
rules with IDs such as `DL-SHORTEN`, `FIN-UP`, `EL-EXP-UP`, `DOC-NEW-REQ`.
ML confidence is kept strictly separate from priority.

---

## 15. UML Diagrams

### 15.1 Use‑Case Diagram
```mermaid
flowchart LR
    U((Supplier))
    subgraph UC[Use Cases]
        UC1[Upload tender PDFs]
        UC2[Run comparison + classification]
        UC3[View diff, category, priority]
        UC4[View explanation + report]
        UC5[Save / view history]
        UC6[Submit feedback correction]
        UC7[Export PDF/CSV/JSON]
        UC8[Enter supplier profile]
    end
    U --> UC1 --> UC2 --> UC3 --> UC4
    U --> UC5
    U --> UC6
    U --> UC7
    U --> UC8
```

### 15.2 Class Diagram (core data types)
```mermaid
classDiagram
    class ComparisonResult {
        +mode: str
        +changes: list~ChangeRecord~
        +summary(): dict
    }
    class ChangeRecord {
        +change_id: str
        +change_type: str
        +original_text: str
        +amended_text: str
        +matching_score: float
        +review_required: bool
    }
    class ImpactRecord {
        +category: str
        +priority: str
        +rationale: str
        +rule_id: str
        +action: str
        +confidence: float
    }
    class Prediction {
        +category: str
        +confidence: float
        +review_required: bool
    }
    class SupplierProfile {
        +experience_years: float
        +annual_turnover: float
        +certificates: list
    }
    class Explanation {
        +category: str
        +explanation_type: str
        +top_terms: list
    }
    class AnalysisResult {
        +comparison: ComparisonResult
        +records: list~ImpactRecord~
        +explanations: dict
    }
    ComparisonResult "1" *-- "0..*" ChangeRecord
    ChangeRecord ..> ImpactRecord : classified into
    Prediction ..> ImpactRecord : feeds
    SupplierProfile ..> ImpactRecord : warns
    Explanation ..> Prediction : explains
    AnalysisResult o-- ComparisonResult
    AnalysisResult o-- "0..*" ImpactRecord
```

### 15.3 Sequence Diagram (end‑to‑end analysis)
```mermaid
sequenceDiagram
    actor U as Supplier
    participant UI as Streamlit
    participant P as integration.pipeline
    participant EX as pdf_extractor
    participant CO as comparator
    participant ML as ml.predict
    participant IM as impact engine
    participant DB as DatabaseManager
    U->>UI: Upload original + amended PDFs
    UI->>P: run_pipeline(bytes, bytes, mode)
    P->>EX: extract_from_bytes()
    EX-->>P: ExtractionResult
    P->>CO: compare_documents()
    CO-->>P: ComparisonResult (ChangeRecords)
    P->>ML: predict_batch(pairs)
    ML-->>P: categories + confidence
    P->>IM: analyze_changes()
    IM-->>P: ImpactRecords (priority/action)
    P-->>UI: AnalysisResult
    opt Save to history
        UI->>DB: save_pipeline_result()
    end
    UI-->>U: Diff, KPIs, report download
```

### 15.4 Activity Diagram (analysis workflow)
```mermaid
flowchart TD
    S((Start)) --> A[Validate + extract PDFs]
    A --> B{Scanned?}
    B -- yes --> W[Warn: OCR/manual needed]
    B -- no --> C[Preprocess + align clauses]
    C --> D[Compare: added/removed/modified]
    D --> E{Model available?}
    E -- yes --> F[ML classify + confidence]
    E -- no --> G[Comparison-only, flag review]
    F --> H[Impact rules: priority/action]
    G --> H
    H --> I[Explain + build report]
    I --> J((End: show + export))
```

### 15.5 Component Diagram
```mermaid
flowchart LR
    subgraph Core[Core packages]
        DP[document_processing]
        CO[comparison]
        ML[ml]
        IM[impact]
    end
    subgraph Support[Support]
        DB[database]
        RP[reporting]
        INT[integration]
        UT[utils]
    end
    UI[Streamlit app.py] --> INT
    INT --> DP --> CO --> ML --> IM
    IM --> RP
    INT --> DB
    UT --> UI
```

---

## 16. Data Flow Diagrams

**Level‑0 (Context):**
```mermaid
flowchart LR
    U((Supplier)) -->|original + amended PDF| S[TenderGuard AI]
    S -->|diff, category, priority, report| U
```

**Level‑1 (internal):**
```mermaid
flowchart TD
    A[Upload] --> B[Extract]
    B --> C[Preprocess]
    C --> D[Compare]
    D --> E[Classify]
    E --> F[Impact]
    F --> G[Explain]
    G --> H[Store?]
    H --> I[Report]
```

---

## 17. ER Diagram (SQLite)

```mermaid
erDiagram
    USERS ||--o{ ANALYSES : owns
    TENDER_DOCUMENTS ||--o{ ANALYSES : "original"
    TENDER_DOCUMENTS ||--o{ ANALYSES : "amended"
    ANALYSES ||--o{ CHANGES : contains
    CHANGES ||--|| IMPACT_ASSESSMENTS : "1:1"
    CHANGES ||--o{ FEEDBACK : receives
    ANALYSES ||--o{ REPORTS : generates
    USERS ||--o{ SUPPLIER_PROFILES : has
    USERS ||--o{ FEEDBACK : submits

    USERS { int user_id PK "local single-user by default" string username }
    TENDER_DOCUMENTS { int document_id PK string filename "metadata only" }
    ANALYSES { int analysis_id PK int user_id FK string mode bool consent_to_save }
    CHANGES { int change_id PK int analysis_id FK string change_type real confidence }
    IMPACT_ASSESSMENTS { int impact_id PK int change_id FK string priority string rule_id }
    FEEDBACK { int feedback_id PK int change_id FK string corrected_label }
    REPORTS { int report_id PK int analysis_id FK string report_type }
    SUPPLIER_PROFILES { int profile_id PK int user_id FK real annual_turnover }
```

**Privacy:** `tender_documents` stores **filename/metadata only** — no PDF
bytes are ever written to the database.

---

## 18. Implementation

- **Language/Framework:** Python 3.10+, Streamlit 1.40.2, Plotly 5.24.1.
- **ML/NLP:** scikit‑learn 1.5.2, pypdf 5.1.0, Difflib, Pandas, NumPy.
- **Storage:** SQLite via `sqlite3` (parameterised queries, transactions,
  PBKDF2 auth, cascading deletes).
- **Reports:** ReportLab (PDF), CSV, JSON.
- **Testing:** pytest (104 tests across Phases 1–10).
- **Deployment:** `.streamlit/config.toml`, `Dockerfile`
  (`python:3.12-slim`, non‑root), `.dockerignore`, `docker-entrypoint.sh`.

The single integration function `run_pipeline()` is the one path used by
the UI, the CLI demos, and the tests, eliminating drift between them.

---

## 19. Testing and Evaluation

Strategy: unit tests per phase + an integration suite covering all required
scenarios (identical docs, deadline/eligibility/certificate/financial
changes, multiple amendments, formatting‑only, corrigendum, corrupted &
scanned PDFs, missing model, low confidence, empty docs, invalid profile)
plus security (SQL injection, auth, ownership, cascade) and performance.

**Separate measurement (Phase 10):** change detection (Phase 4) and ML
classification (Phase 5) are evaluated independently.

---

## 20. Results and Discussion

### 20.1 Model selection (validation split, synthetic)
| Model | Validation macro‑F1 |
|-------|--------------------|
| Logistic Regression | **1.00** (selected) |
| Calibrated Linear SVM | 1.00 |
| Random Forest | 1.00 |
| Multinomial Naive Bayes | 0.9795 |
| Keyword baseline | 0.6135 |

The winner's **held‑out test macro‑F1 = 1.00**; the keyword baseline test
macro‑F1 = 0.6706 — ML clearly beats the transparent heuristic.

### 20.2 Integration measurement (Phase 10, held‑out)
- Change detection: **4/4** seeded edits recovered, **0** spurious, 1
  unchanged pair correctly ignored.
- Classification: accuracy **1.00**, macro‑F1 **1.00**,
  **important‑change recall 1.00**, **false alerts per tender = 0**, on
  **140 test rows across 14 tenders** (grouped split).

### 20.3 Sample explanation (per‑prediction terms)
From the fixture run: *Eligibility Change* → `bidder, experience`;
*Financial Change* → `emd, deposit`; *Deadline Change* → `bids, hours`;
*Document Requirement Change* → `certificate`. Confidence ranged
0.73–0.996 across the five detected changes.

### 20.4 Discussion & honesty
The perfect scores are expected: the synthetic generator produces
clean, well‑separated templates per category. They validate the **pipeline
and engineering**, not real‑world accuracy. Real‑data evaluation is a
documented future step; the schema, annotation guide and feedback loop
are already in place to support it.

---

## 21. Advantages

- **Local & private:** no document leaves the machine by default.
- **Explainable:** every prediction shows supporting terms + a rule ID.
- **No paid APIs / GPU:** runs on a laptop.
- **Honest:** synthetic data clearly labelled; no fabricated metrics.
- **Robust:** typed PDF errors, scan warnings, graceful no‑model mode.
- **Secure:** parameterised SQL, auth, ownership checks, no file bytes in DB.
- **Well‑tested:** 104 automated tests, including security & integration.

---

## 22. Limitations

- Trained on **synthetic** data; real‑world accuracy unverified.
- PDF extraction can be imperfect for complex tables / scanned pages.
- Single‑user local SQLite (not built for high‑concurrency multi‑tenant).
- Classifier is linear TF‑IDF; limited on very paraphrased amendments.
- English‑only; no Indic‑language OCR yet.
- Decision‑support only — not a legal/financial authority.

---

## 23. Future Enhancements (proposed — NOT yet implemented)

- Collect and annotate **real** tender amendments; re‑evaluate honestly.
- **Transformer** classifiers (e.g. Legal‑BERT) with attention explanations.
- **Indic‑language OCR** + multilingual clause alignment.
- **REST API** + multi‑user deployment with role‑based access control.
- Migrate storage to **PostgreSQL** for concurrent, durable cloud use.
- **Active learning**: retrain from stored feedback corrections.
- Portal monitoring/alerting for new corrigenda.

> These are proposals; the current deliverable is the implemented,
> tested Phases 1–11 system described above.

---

## 24. Conclusion

TenderGuard AI delivers a complete, explainable, privacy‑preserving
tender‑amendment analysis pipeline — from PDF ingestion to downloadable
reports — using only open‑source, local tooling. It is implemented,
integration‑tested (104 tests), and packaged for local, Docker, and
Community‑Cloud deployment. The work demonstrates sound engineering
practice: modular architecture, honest evaluation, security‑by‑design, and
transparent decision support suitable for a final‑year project and for
real supplier use once validated on genuine data.

---

## 25. References

1. Salton, G., & Buckley, C. (1988). *Term-weighting approaches in automatic
   text retrieval.* Information Processing & Management, 24(5), 513–523.
2. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to
   Information Retrieval.* Cambridge University Press. (https://nlp.stanford.edu/IR-book/)
3. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning.*
   Springer.
4. McCallum, A., & Nigam, K. (1998). *A comparison of event models for
   Naive Bayes text classification.* AAAI Workshop on Learning for Text Categorization.
5. Cortes, C., & Vapnik, V. (1995). *Support-vector networks.* Machine
   Learning, 20(3), 273–297.
6. Breiman, L. (2001). *Random forests.* Machine Learning, 45(1), 5–32.
7. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.*
   Journal of Machine Learning Research, 12, 2825–2830.
8. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing
   with Python.* O'Reilly.
9. Streamlit. *Streamlit documentation.* https://docs.streamlit.io
10. ReportLab. *ReportLab PDF toolkit.* https://www.reportlab.com
11. pypdf. *pypdf documentation.* https://pypdf.readthedocs.io
12. Government e‑Marketplace (GeM). https://gem.gov.in
13. Central Public Procurement Portal (CPPP). https://eprocure.gov.in
14. Tamil Nadu e‑Procurement. https://tntenders.gov.in

---

*Prepared as the Phase‑12 documentation deliverable. All performance figures
are from the project's own pipeline on its synthetic dataset and are not
claimed as real‑world results.*
