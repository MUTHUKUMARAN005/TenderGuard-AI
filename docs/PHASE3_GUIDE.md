# Phase 3 Guide — PDF Extraction & NLP Preprocessing

## Goal
Extract structured, page-referenced text from tender PDFs.
Exit criterion (FRD §9): **PDF fixtures pass.**

## What Phase 3 delivers
- `src/document_processing/pdf_extractor.py` — validation (FR-02),
  page-wise extraction (FR-03), header/footer removal, scanned
  detection (FR-04/05), optional local Tesseract OCR, JSON output.
- `src/document_processing/text_preprocessor.py` — Unicode
  normalization, whitespace cleanup, paragraph/sentence segmentation,
  clause detection, date/amount extraction.
- `scripts/generate_fixture_pdfs.py` — 4 demonstration fixture PDFs.
- `scripts/demo_extraction.py` — end-to-end demo report.
- `tests/test_phase3_pdf.py` — 14 tests.

> Note: files live under `src/document_processing/` (the Phase 1
> architecture) rather than flat `src/` — same modules, modular layout.

## Run
```powershell
cd TenderGuard_AI
.\.venv\Scripts\Activate.ps1
python scripts/generate_fixture_pdfs.py
python scripts/demo_extraction.py
pytest tests/ -v
```

## Expected output
- Demo prints per-document page counts, warnings, clause refs,
  dates and amounts. The scanned fixture shows `Scanned: True` with
  low-text warnings — nothing is silently discarded.
- All tests pass (31 total: 7 + 9 + 15).

## Optional OCR
Install `pytesseract` + `pdf2image` and the Tesseract binary, then call
`extract_text_from_pdf(path, use_ocr=True)`. Without them, scanned PDFs
raise a clear `ScannedPdfError` explaining the requirement — no paid API.

## Compatibility
- Phase 4 (comparison) consumes `ExtractionResult` / `PreprocessedDocument`.
- Phase 6 (impact) consumes per-page `dates` / `amounts`.
- No changes to Phase 1/2 files.
