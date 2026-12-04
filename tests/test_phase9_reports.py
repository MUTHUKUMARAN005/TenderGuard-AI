"""Phase 9 tests — explainability and report generation.

Run:  pytest tests/ -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.reporting.explainability import (  # noqa: E402
    Explanation,
    explain_batch,
    explain_prediction,
)
from src.reporting.report_generator import (  # noqa: E402
    DISCLAIMER,
    LIMITATIONS,
    build_report_bundle,
    generate_csv_report,
    generate_json_report,
    generate_pdf_report,
    generate_reports,
)


def _sample_analysis():
    """A real pipeline result on the bundled fixtures (no persistence)."""
    from src.comparison.document_comparator import compare_documents
    from src.document_processing.pdf_extractor import extract_text_from_pdf
    from src.document_processing.text_preprocessor import preprocess_document
    from src.impact.recommendation_engine import analyze_changes

    raw = config.DATA_RAW_DIR
    original = preprocess_document(
        extract_text_from_pdf(raw / "fixture_tender_original.pdf"))
    revised = preprocess_document(
        extract_text_from_pdf(raw / "fixture_tender_revised.pdf"))
    comparison = compare_documents(original, revised, mode="Revised Tender")
    records = analyze_changes(comparison.changes)
    return {
        "mode": "Revised Tender",
        "original_name": "fixture_tender_original.pdf (DEMONSTRATION)",
        "amended_name": "fixture_tender_revised.pdf (DEMONSTRATION)",
        "comparison": comparison,
        "records": records,
    }


def test_explain_prediction_returns_word_terms():
    exp = explain_prediction(
        "The EMD is Rs. 50,000/- payable with the bid.",
        "The EMD is Rs. 1,00,000/- payable with the bid.",
    )
    assert exp.explanation_type == "per_prediction"
    assert exp.category == "Financial Change"
    assert exp.confidence is not None and 0 <= exp.confidence <= 1
    assert len(exp.top_terms) > 0
    # Terms are stripped of the "word:" prefix and are human-readable.
    assert all(":" not in t.term for t in exp.top_terms)
    assert any("emd" in t.term.lower() or "1,00,000" in t.term for t in exp.top_terms)


def test_explain_batch_matches_single():
    pairs = [
        ("Original deadline 15-01-2026.", "Revised deadline 30-01-2026."),
        ("EMD Rs. 50,000/-", "EMD Rs. 1,00,000/-"),
    ]
    exps = explain_batch(pairs)
    assert len(exps) == 2
    assert all(isinstance(e, Explanation) for e in exps)
    assert exps[0].category == "Deadline Change"
    assert exps[1].category == "Financial Change"


def test_explain_global_fallback_for_random_forest():
    from src.ml.features import combine_text
    from src.ml.predict import model_available
    if not model_available():
        import pytest
        pytest.skip("No trained model available")
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline

    base = joblib.load(config.BEST_MODEL_PATH)
    tfidf = base.named_steps["tfidf"]
    rf = Pipeline([
        ("tfidf", tfidf),
        ("clf", RandomForestClassifier(n_estimators=20, random_state=42)),
    ])
    rf.fit([combine_text("a", "b"), combine_text("c", "d")],
           ["Deadline Change", "Financial Change"])
    exp = explain_prediction("EMD Rs. 50,000/-", "EMD Rs. 1,00,000/-",
                             pipeline=rf)
    assert exp.explanation_type == "global"
    assert len(exp.top_terms) > 0


def test_build_report_bundle_counts():
    analysis = _sample_analysis()
    bundle = build_report_bundle(analysis)
    assert bundle["disclaimer"] == DISCLAIMER
    assert len(bundle["limitations"]) == len(LIMITATIONS)
    n = len(analysis["records"])
    assert bundle["summary"]["total_changes"] == n
    assert n > 0
    assert len(bundle["changes"]) == n
    # Every change carries the required fields for the FRD display list.
    for ch in bundle["changes"]:
        for key in ("category", "original_text", "amended_text",
                    "original_page", "amended_page", "priority", "action"):
            assert key in ch


def test_generate_json_and_csv(tmp_path):
    analysis = _sample_analysis()
    jpath = generate_json_report(analysis, tmp_path / "r.json")
    cpath = generate_csv_report(analysis, tmp_path / "r.csv")
    assert jpath.exists() and jpath.stat().st_size > 0
    assert cpath.exists() and cpath.stat().st_size > 0
    data = json.loads(jpath.read_text(encoding="utf-8"))
    assert "disclaimer" in data and "changes" in data
    assert cpath.read_text(encoding="utf-8").startswith("change_id,")


def test_generate_pdf_report(tmp_path):
    analysis = _sample_analysis()
    ppath = generate_pdf_report(analysis, tmp_path / "r.pdf")
    assert ppath.exists()
    raw = ppath.read_bytes()
    assert raw[:4] == b"%PDF"
    assert len(raw) > 2000  # real content, not a stub


def test_generate_reports_all_three(tmp_path):
    analysis = _sample_analysis()
    paths = generate_reports(analysis, tmp_path, base_name="tg")
    assert set(paths) == {"json", "csv", "pdf"}
    assert all(p.exists() for p in paths.values())


def test_report_includes_explanations(tmp_path):
    analysis = _sample_analysis()
    pairs = [(r.original_text, r.amended_text) for r in analysis["records"]]
    exps = explain_batch(pairs)
    explanations = {r.change_id: e for r, e in zip(analysis["records"], exps)}
    bundle = build_report_bundle(analysis, explanations)
    # At least one change should carry explanation terms.
    assert any(ch["explanation_terms"] for ch in bundle["changes"])
    # And the PDF still builds with explanations attached.
    p = generate_pdf_report(analysis, tmp_path / "exp.pdf", explanations)
    assert p.exists() and p.read_bytes()[:4] == b"%PDF"
