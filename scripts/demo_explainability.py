"""Phase 9 demo — explainability + automated report generation.

Runs the full pipeline on the bundled fixtures (no persistence), shows
per-prediction explanations, and writes PDF/CSV/JSON reports to
reports/.

Run:  python scripts/demo_explainability.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

from src.comparison.document_comparator import compare_documents  # noqa: E402
from src.document_processing.pdf_extractor import extract_text_from_pdf  # noqa: E402
from src.document_processing.text_preprocessor import preprocess_document  # noqa: E402
from src.impact.recommendation_engine import analyze_changes  # noqa: E402
from src.reporting.explainability import explain_batch  # noqa: E402
from src.reporting.report_generator import generate_reports  # noqa: E402


def main() -> None:
    print("Phase 9 — Explainability & Report Generation Demo")
    print("=" * 60)

    raw = config.DATA_RAW_DIR
    original = preprocess_document(
        extract_text_from_pdf(raw / "fixture_tender_original.pdf"))
    revised = preprocess_document(
        extract_text_from_pdf(raw / "fixture_tender_revised.pdf"))
    comparison = compare_documents(original, revised, mode="Revised Tender")
    records = analyze_changes(comparison.changes)
    print(f"Detected {len(records)} change(s): {comparison.summary}")

    pairs = [(r.original_text, r.amended_text) for r in records]
    explanations = explain_batch(pairs)
    expl_map = {r.change_id: e for r, e in zip(records, explanations)}

    print("\nPer-change explanations (top contributing terms):")
    for r in records:
        e = expl_map[r.change_id]
        terms = ", ".join(f"{t.term} ({t.contribution})" for t in e.top_terms)
        print(f"  {r.change_id} [{e.category} | conf {e.confidence}] "
              f"-> {terms}")

    analysis = {
        "mode": "Revised Tender",
        "original_name": "fixture_tender_original.pdf (DEMONSTRATION)",
        "amended_name": "fixture_tender_revised.pdf (DEMONSTRATION)",
        "comparison": comparison,
        "records": records,
    }
    paths = generate_reports(analysis, config.REPORTS_DIR,
                             base_name="demonstration_analysis")
    print("\nGenerated reports:")
    for kind, p in paths.items():
        print(f"  {kind.upper():5} -> {p}  ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
