"""Demo: full pipeline PDF -> comparison -> ML -> impact -> actions.

Run from the project root::

    python scripts/generate_fixture_pdfs.py   # first time only
    python scripts/train_model.py             # first time only
    python scripts/demo_impact.py

Shows per-change category, confidence, priority, rationale, action,
review flags and a sample supplier-profile warning.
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
from src.impact.recommendation_engine import (  # noqa: E402
    SupplierProfile,
    analyze_changes,
)


def _load(name: str):
    return preprocess_document(
        extract_text_from_pdf(config.DATA_RAW_DIR / name)
    )


def main() -> int:
    original = _load("fixture_tender_original.pdf")
    revised = _load("fixture_tender_revised.pdf")

    comparison = compare_documents(original, revised, mode="Revised Tender")
    print(f"Detected {len(comparison.changes)} changes.\n")

    # Sample supplier profile: 4 years experience, Rs. 15 lakh turnover.
    profile = SupplierProfile(
        experience_years=4,
        annual_turnover=1_500_000,
        certificates=["GST registration certificate"],
    )

    records = analyze_changes(comparison.changes, profile=profile)
    for r in records:
        print("=" * 70)
        print(f"[{r.change_id}] {r.category} | Priority: {r.priority} "
              f"| Confidence: {r.confidence} | Review: {r.review_required}")
        print(f"  Rule: {r.rule_id}")
        print(f"  Rationale: {r.rationale}")
        print(f"  Action: {r.action}")
        print(f"  Urgency: {r.urgency}")
        if r.supplier_warning:
            print(f"  Supplier: {r.supplier_warning}")
        print(f"  Evidence: p.{r.original_page} -> p.{r.amended_page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
