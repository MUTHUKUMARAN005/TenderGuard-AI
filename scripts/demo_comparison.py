"""Demo: compare fixture PDFs in both analysis modes.

Run from the project root::

    python scripts/generate_fixture_pdfs.py   # first time only
    python scripts/demo_comparison.py

Shows:
1. Revised-tender mode (original vs revised fixture) — expect modified
   deadline, EMD and eligibility clauses.
2. Corrigendum mode (original vs corrigendum fixture) — expect the two
   explicitly amended clauses; all other original clauses must NOT be
   reported as removed.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.comparison.document_comparator import compare_documents  # noqa: E402
from src.document_processing.pdf_extractor import extract_text_from_pdf  # noqa: E402
from src.document_processing.text_preprocessor import preprocess_document  # noqa: E402


def _load(name: str):
    path = config.DATA_RAW_DIR / name
    return preprocess_document(extract_text_from_pdf(path))


def _show(result, title: str) -> None:
    print("=" * 70)
    print(title)
    print("=" * 70)
    print(f"Summary: {result.summary}")
    for w in result.warnings:
        print(f"  ⚠️  {w}")
    for c in result.changes:
        print(f"\n[{c.change_id}] {c.change_type.upper()} "
              f"| clause={c.clause_ref} | score={c.matching_score} "
              f"| review={c.review_required}")
        print(f"  Original (p.{c.original_page}): {c.original_text[:110]}")
        print(f"  Amended  (p.{c.amended_page}): {c.amended_text[:110]}")
        if c.old_dates or c.new_dates:
            print(f"  Dates: {c.old_dates} -> {c.new_dates}")
        if c.old_amounts or c.new_amounts:
            print(f"  Amounts: {c.old_amounts} -> {c.new_amounts}")
        if c.review_reason:
            print(f"  Review reason: {c.review_reason}")


def main() -> int:
    original = _load("fixture_tender_original.pdf")
    revised = _load("fixture_tender_revised.pdf")
    corrigendum = _load("fixture_corrigendum.pdf")

    _show(
        compare_documents(original, revised, mode="Revised Tender"),
        "MODE 1 — Original vs Revised Tender",
    )
    _show(
        compare_documents(original, corrigendum, mode="Standalone Corrigendum"),
        "MODE 2 — Original vs Standalone Corrigendum",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
