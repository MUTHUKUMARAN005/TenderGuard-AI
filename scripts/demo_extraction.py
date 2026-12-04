"""Demo: extract + preprocess the fixture PDFs and print a report.

Run from the project root::

    python scripts/generate_fixture_pdfs.py   # first time only
    python scripts/demo_extraction.py

Shows page-wise extraction, header/footer removal, clause detection,
date/amount preservation, and scanned-PDF warnings.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.document_processing.pdf_extractor import extract_text_from_pdf  # noqa: E402
from src.document_processing.text_preprocessor import preprocess_document  # noqa: E402

FIXTURES = [
    "fixture_tender_original.pdf",
    "fixture_tender_revised.pdf",
    "fixture_corrigendum.pdf",
    "fixture_scanned.pdf",
]


def main() -> int:
    for name in FIXTURES:
        path = config.DATA_RAW_DIR / name
        print("=" * 70)
        print(f"DOCUMENT: {name}")
        print("=" * 70)
        if not path.exists():
            print("  (missing — run: python scripts/generate_fixture_pdfs.py)")
            continue
        result = extract_text_from_pdf(path)
        print(f"  Pages: {result.info.page_count} | "
              f"Total chars: {result.total_chars} | "
              f"Scanned: {result.is_scanned} | OCR: {result.ocr_used}")
        print(f"  Headers/footers removed: {result.headers_footers_removed}")
        for w in result.warnings:
            print(f"  ⚠️  {w}")
        doc = preprocess_document(result)
        print(f"  Sentences: {len(doc.all_sentences)} | "
              f"Clause refs: {doc.all_clause_refs}")
        for page in doc.pages:
            print(f"  --- Page {page.page_number} ---")
            print(f"      Dates: {page.dates}")
            print(f"      Amounts: {page.amounts}")
            for s in page.sentences[:3]:
                print(f"      • {s[:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
