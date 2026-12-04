# TenderGuard AI — 50 Technical Viva Questions & Answers

Covers Python, NLP, Machine Learning, dataset preparation, software
architecture, and project innovation. Answers reflect the **actual
implemented** system (Phases 1–11).

---

### Python & Tooling

**1. Which Python version and why?**
Python 3.10+ (developed on 3.12/3.13). Modern typing, `pathlib` paths, and
compatibility with scikit‑learn 1.5.2 and Streamlit 1.40.2.

**2. How do you manage dependencies?**
A single pinned `requirements.txt`; a virtual environment (`.venv`); `pip
install -r requirements.txt`. Docker uses the same file for reproducibility.

**3. What is `pathlib` and why use it?**
`pathlib.Path` gives OS‑agnostic paths (Windows/Linux/macOS) and is the basis
of `config.py`'s `BASE_DIR` so the project runs unchanged everywhere.

**4. How are imports kept consistent across phases?**
Each phase is a package (`src/comparison`, `src/ml`, …) with `__init__.py`;
modules add the project root to `sys.path` and import via
`src.<pkg>.<module>` absolute paths.

**5. How do you run tests and what is the count?**
`pytest tests/ -v` — **104 tests** across Phases 1–10 pass.

**6. What build/runtime tools are used?**
Streamlit (UI), joblib (model persistence), pytest (tests), ReportLab (PDF),
Plotly (charts), SQLite (storage).

---

### NLP & PDF Processing

**7. How is text extracted from PDFs?**
`pypdf.PdfReader` page‑by‑page in `pdf_extractor.py`; results are stored in
structured `ExtractionResult`/`PageRecord` objects.

**8. What happens with scanned PDFs?**
Pages with <50 chars average are flagged `is_scanned` and a warning is shown;
optional local Tesseract OCR can be enabled (no paid API).

**9. How are headers/footers handled?**
Lines repeated across ≥50% of pages (digit‑normalised, so "Page 1 of 3" /
"Page 2 of 3" match) are detected and stripped.

**10. What normalisation is applied?**
NFKC Unicode normalisation, whitespace cleanup, hyphen‑break joining —
while **preserving numbers, dates, negations and money** for the impact rules.

**11. How are clauses segmented?**
Paragraphs are split, then further split at clause‑heading lines
(`Clause 2.1`, `5.2.1`, `Section 3`…) so each clause aligns independently.

**12. How are dates and amounts extracted?**
Regex patterns in `text_preprocessor` and `impact_analyzer`
(`extract_dates`, `extract_amounts`, `parse_first_amount`, `parse_number_near`).

**13. Why keep values intact during preprocessing?**
The impact rules reason about *direction/magnitude* (deadline shortened,
EMD increased); destroying "Rs. 50,000" would break them.

---

### Comparison Engine

**14. How are original and amended clauses matched?**
Two stages: (1) clause‑ID matching for shared refs; (2) greedy TF‑IDF cosine
matching above `SIMILARITY_MATCH_THRESHOLD` (0.30).

**15. How is a change typed?**
Identical → unchanged; punctuation/whitespace‑only → formatting‑only
(suppressed); otherwise modified; unmatched → added/removed.

**16. What is the difference between the two modes?**
"Revised Tender" may report removals; "Standalone Corrigendum" never treats
unmentioned original clauses as deleted (FR‑08) — they are counted as
`not_mentioned`.

**17. How is low‑confidence alignment handled?**
Pairs scoring below `REVIEW_SCORE_THRESHOLD` (0.60) are flagged
`review_required` rather than asserted.

**18. What diff technique shows evidence?**
Difflib sentence‑level diff produces added/removed sentences, rendered with
word‑level `<mark>` highlighting in the UI.

---

### Machine Learning

**19. What is the feature representation?**
TF‑IDF **FeatureUnion** of word unigram‑bigram and char‑`wb` 3–5‑gram
vectorizers; texts combined as `ORIGINAL: … [SEP] AMENDED: …`.

**20. Which models were compared?**
Logistic Regression, Multinomial Naive Bayes, Calibrated Linear SVM,
Random Forest, plus a keyword baseline.

**21. How was the model selected?**
By **validation macro‑F1** on a grouped held‑out split (LR/SVM/RF = 1.00,
NB = 0.9795; baseline 0.6135). Logistic Regression was chosen.

**22. Why Logistic Regression specifically?**
Highest validation macro‑F1 *and* linear coefficients enable direct
per‑prediction explanations (`coef × tfidf`).

**23. What is grouped splitting and why?**
`GroupShuffleSplit` by `tender_id` ensures no tender appears in more than one
of train/val/test — prevents leakage across an amendment group.

**24. How is confidence obtained?**
`predict_proba` per class; confidence = probability of the predicted class.
Below `LOW_CONFIDENCE_THRESHOLD` (0.50) ⇒ review flag.

**25. What if no model is trained?**
`ModelNotTrainedError` is caught; the system falls back to comparison‑only
output (category "Other Change", all flagged for review).

**26. How is the model persisted?**
`joblib.dump` to `models/best_model.joblib`; metrics to `models/metrics.json`
with a synthetic‑data provenance note.

---

### Math Concepts

**27. Explain TF‑IDF.**
`tfidf = tf × idf`, where `idf = log(N/df)`. Common terms are down‑weighted,
rare discriminative terms up‑weighted.

**28. Explain cosine similarity.**
Dot product divided by the product of magnitudes; measures angle, so
document length doesn't matter. Used to align clauses.

**29. Explain Logistic Regression.**
Maps `w·x + b` through a softmax/sigmoid to class probabilities; trained by
maximum likelihood with L2 regularisation.

**30. Define precision, recall, F1.**
Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = harmonic mean. They trade
off; F1 summarises both.

**31. What is macro‑F1 and why use it?**
Average of per‑class F1 with equal weight — prevents rare classes from being
hidden by large ones; it was the selection metric.

**32. What is the "important‑change recall" metric you report?**
Of all changes whose true category is important (not "Other Change"), the
fraction correctly predicted as important. Measures the system never
dismissing a real change.

**33. What are "false alerts per tender"?**
Per‑tender count of "Other Change" ground‑truth rows wrongly predicted as an
important category — measures over‑flagging.

---

### Dataset Preparation

**34. How big is the dataset and how is it structured?**
700 rows = 7 categories × 100, organised as 70 tenders × 10 amendments.

**35. Is the data real?**
No — it is **synthetic**, explicitly labelled `data_origin = synthetic`. A
collection/annotation guide exists for real Indian‑portal data (future).

**36. What validation is applied?**
A 10‑point schema validator rejects dishonest labels, drops
duplicates/missing, and normalises while preserving values.

**37. How is honesty enforced?**
Synthetic rows can never be marked "real"; metrics JSON states the synthetic
provenance; reports carry a disclaimer.

**38. What 7 categories are used?**
Deadline, Document Requirement, Eligibility, Financial, Technical
Specification, Contract Condition, Other Change.

---

### Software Architecture

**39. Describe the layering.**
UI → `integration.pipeline.run_pipeline` → document_processing → comparison →
ml → impact → reporting → (optional) database.

**40. What is the single integration point?**
`run_pipeline()` in `src/integration/pipeline.py` — used by the Streamlit
app, CLI demos, and tests, so behaviour never diverges.

**41. How is the UI kept in sync with the backend?**
Nothing is hardcoded; all KPIs/charts come from `compute_kpis()` over the
live `last_analysis` object.

**42. How are uploads kept private?**
`extract_from_bytes` writes to a temp file, extracts, then **deletes** it;
no PDF bytes are ever persisted (DB stores metadata only).

**43. How is SQL injection prevented?**
Every query uses **parameterised** placeholders; the malicious string
`'); DROP TABLE analyses; --` is stored literally, never executed.

**44. What security does the database have?**
PBKDF2 password hashing with per‑user salt, ownership checks
(`OwnershipError`), and `ON DELETE CASCADE` for history deletion.

---

### Explainability & Reporting

**45. How are predictions explained?**
For linear models, top contributing `coef × tfidf` terms per instance; for
tree models, global feature importances are shown and explicitly labelled
"global", never confused with this prediction.

**46. What does a report contain?**
Title, tender info, executive summary, change‑comparison table, impact
assessment, recommendations, limitations, and a disclaimer.

**47. Which export formats are supported?**
PDF (ReportLab), CSV, JSON — generated only from the real analysis.

---

### Innovation & Decisions

**48. What is the key innovation?**
An **integrated, explainable, privacy‑first** pipeline: change detection and
ML classification are measured *separately*, and every output carries
auditable evidence and a disclaimer.

**49. How does it degrade gracefully?**
Works without a trained model (comparison‑only), without OCR (warnings), and
with scanned/empty/corrupt inputs (typed errors, no crash).

**50. Why is it suitable as a final‑year project?**
It spans the full lifecycle — dataset, NLP, ML, rules, DB, UI, explainability,
testing, deployment — with honest evaluation, security awareness, and clear
separation of implemented work from future enhancements.

---

*Answers reflect the implemented TenderGuard AI system (Phases 1–11).*
