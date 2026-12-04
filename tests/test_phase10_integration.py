"""Phase 10 — full system integration & testing.

Covers the FRD integration scenarios end-to-end (PDF bytes -> report):
identical docs, deadline / eligibility / certificate / financial changes,
multiple amendments, formatting-only, standalone corrigendum, corrupted
PDF, scanned PDF, missing model, low-confidence, empty docs, invalid
supplier profile. Plus performance, file-validation, SQL-injection /
DB-security and the separate change-detection vs classification
measurement on held-out data.

Run:  pytest tests/test_phase10_integration.py -v
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.integration.pipeline import (  # noqa: E402
    AnalysisResult,
    run_pipeline,
    run_pipeline_on_paths,
    validate_supplier_profile,
)
from src.integration import evaluation as ev  # noqa: E402
from src.document_processing.pdf_extractor import (  # noqa: E402
    InvalidPdfError,
    PdfProcessingError,
)
from src.database.db_manager import DatabaseManager, OwnershipError, DatabaseError_  # noqa: E402
from src.ml.predict import Prediction  # noqa: E402
from src.reporting.report_generator import build_report_bundle  # noqa: E402

RAW = config.DATA_RAW_DIR


# ---------------------------------------------------------------------------
# PDF builder helpers
# ---------------------------------------------------------------------------
def _make_pdf(clauses: list[str]) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    y = h - 60
    for line in clauses:
        c.drawString(50, y, line)
        y -= 16
    c.showPage()
    c.save()
    return buf.getvalue()


ORIG = ["Clause 2.1 Eligibility: the bidder should have 3 years of experience.",
        "Clause 2.2 EMD: the Earnest Money Deposit is Rs. 50,000/-.",
        "Clause 3.1 Deadline: last date for submission of bids is 15-01-2026.",
        "Clause 3.2 Documents: submission of ISO certificate is optional."]
REV = ["Clause 2.1 Eligibility: the bidder should have 5 years of experience.",
       "Clause 2.2 EMD: the Earnest Money Deposit is Rs. 1,00,000/-.",
       "Clause 3.1 Deadline: last date for submission of bids is extended to 30-01-2026.",
       "Clause 3.2 Documents: submission of ISO certificate is mandatory."]


@pytest.fixture(scope="module")
def fixture_result():
    """Real end-to-end run on the bundled demonstration fixtures."""
    return run_pipeline_on_paths(
        RAW / "fixture_tender_original.pdf", RAW / "fixture_tender_revised.pdf",
        mode="Revised Tender",
    )


# ---------------------------------------------------------------------------
# End-to-end sanity on the real fixtures (ties all phases together)
# ---------------------------------------------------------------------------
def test_fixture_pipeline_runs_end_to_end(fixture_result):
    assert isinstance(fixture_result, AnalysisResult)
    assert fixture_result.model_used is True
    assert len(fixture_result.records) == 5
    cats = {r.category for r in fixture_result.records}
    assert "Eligibility Change" in cats
    assert "Financial Change" in cats
    assert "Deadline Change" in cats
    assert "Document Requirement Change" in cats
    # Explanations present because a model exists.
    assert fixture_result.explanations


# ---------------------------------------------------------------------------
# Scenario 1: identical documents
# ---------------------------------------------------------------------------
def test_identical_documents_no_changes():
    text = ["Clause 1: delivery within 45 days.", "Clause 2: EMD Rs. 50,000/-."]
    res = run_pipeline(_make_pdf(text), _make_pdf(text), mode="Revised Tender")
    assert res.comparison.summary["total_changes"] == 0
    assert res.comparison.unchanged_count >= 1
    assert res.records == []


# ---------------------------------------------------------------------------
# Scenario 2-5: specific amendment types
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("orig,amend,expected", [
    ("The last date for submission of bids is 15-01-2026.",
     "The last date for submission of bids is extended to 30-01-2026.",
     "Deadline Change"),
    ("The bidder should have 3 years of experience in similar works.",
     "The bidder should have 5 years of experience in similar works.",
     "Eligibility Change"),
    ("Submission of the ISO certificate is optional.",
     "Submission of the ISO certificate is mandatory.",
     "Document Requirement Change"),
    ("The Earnest Money Deposit is Rs. 50,000/-.",
     "The Earnest Money Deposit is Rs. 1,00,000/-.",
     "Financial Change"),
])
def test_specific_change_types(orig, amend, expected):
    res = run_pipeline(_make_pdf([orig]), _make_pdf([amend]), mode="Revised Tender")
    assert res.comparison.summary["total_changes"] == 1
    rec = res.records[0]
    assert rec.category == expected
    assert rec.confidence is not None and rec.confidence > 0.5


# ---------------------------------------------------------------------------
# Scenario 6: multiple amendments in one document
# ---------------------------------------------------------------------------
def test_multiple_amendments():
    res = run_pipeline(_make_pdf(ORIG), _make_pdf(REV), mode="Revised Tender")
    assert res.comparison.summary["total_changes"] >= 3
    cats = {r.category for r in res.records}
    assert "Eligibility Change" in cats
    assert "Financial Change" in cats
    assert "Deadline Change" in cats


# ---------------------------------------------------------------------------
# Scenario 7: formatting-only modifications are suppressed
# ---------------------------------------------------------------------------
def test_formatting_only_suppressed():
    res = run_pipeline(
        _make_pdf(["The EMD is Rs.50,000/- payable with the bid."]),
        _make_pdf(["The EMD is Rs. 50,000 /- payable with the bid."]),
        mode="Revised Tender",
    )
    assert res.comparison.summary["total_changes"] == 0
    assert res.comparison.formatting_only_count >= 1
    assert res.records == []


# ---------------------------------------------------------------------------
# Scenario 8: standalone corrigendum never reports removals (FR-08)
# ---------------------------------------------------------------------------
def test_standalone_corrigendum_no_removals():
    original = [
        "Clause 1 Eligibility: 3 years experience required.",
        "Clause 2 EMD: Rs. 50,000/-.",
        "Clause 3 Deadline: 15-01-2026.",
        "Clause 4 Documents: GST cert required.",
        "Clause 5 Delivery: 45 days.",
    ]
    corrigendum = [
        "Clause 1 Eligibility is amended: 5 years experience required.",
        "Clause 3 Deadline is amended: extended to 30-01-2026.",
    ]
    res = run_pipeline(_make_pdf(original), _make_pdf(corrigendum),
                       mode="Standalone Corrigendum")
    assert res.comparison.summary["removed"] == 0
    assert res.comparison.not_mentioned_count > 0
    # Positive amendments are still reported.
    assert res.comparison.summary["total_changes"] > 0


# ---------------------------------------------------------------------------
# Scenario 9: corrupted PDF files
# ---------------------------------------------------------------------------
def test_corrupted_pdf_raises():
    bad = b"%PDF-1.4\n<< /Type /Catalog /Broken >>\n"
    with pytest.raises(PdfProcessingError):
        run_pipeline(bad, _make_pdf(["hello"]), original_filename="corrupt.pdf")


def test_wrong_extension_rejected():
    with pytest.raises(InvalidPdfError):
        run_pipeline(b"not a pdf at all", _make_pdf(["x"]),
                     original_filename="doc.txt")


# ---------------------------------------------------------------------------
# Scenario 10: scanned PDFs
# ---------------------------------------------------------------------------
def test_scanned_pdf_detected():
    scanned = (RAW / "fixture_scanned.pdf").read_bytes()
    res = run_pipeline(scanned, _make_pdf(["some clause text"]),
                       original_filename="fixture_scanned.pdf")
    assert res.comparison.original_document  # ran without crashing
    assert any("scanned" in w.lower() for w in res.warnings)


# ---------------------------------------------------------------------------
# Scenario 11: missing trained model degrades gracefully
# ---------------------------------------------------------------------------
def test_missing_model_graceful(monkeypatch, tmp_path):
    missing = tmp_path / "no_model.joblib"
    monkeypatch.setattr(config, "BEST_MODEL_PATH", missing)
    import src.ml.predict as pred
    monkeypatch.setattr(pred, "_pipeline", None)

    res = run_pipeline(_make_pdf(ORIG), _make_pdf(REV), mode="Revised Tender")
    assert res.model_used is False
    # Comparison + impact still run end-to-end without a model.
    assert res.comparison.summary["total_changes"] == len(res.records) >= 3
    # Without ML, category is unknown and everything is flagged for review.
    assert all(r.category == "Other Change" for r in res.records)
    assert all(r.review_required for r in res.records)


# ---------------------------------------------------------------------------
# Scenario 12: low-confidence classifications flagged for review
# ---------------------------------------------------------------------------
def test_low_confidence_flagged(monkeypatch):
    import src.ml.predict as mlpred

    def fake_batch(pairs):
        return [
            Prediction(category="Other Change", confidence=0.30,
                       review_required=True, model_version="stub",
                       original_text=o, amended_text=a)
            for o, a in pairs
        ]

    # analyze_changes imports predict_batch locally, so patch the source.
    monkeypatch.setattr(mlpred, "predict_batch", fake_batch)
    res = run_pipeline(_make_pdf(ORIG), _make_pdf(REV), mode="Revised Tender")
    assert all(r.review_required for r in res.records)
    assert all(r.confidence is not None and r.confidence < 0.5 for r in res.records)


# ---------------------------------------------------------------------------
# Scenario 13: empty documents
# ---------------------------------------------------------------------------
def test_empty_documents_no_crash():
    empty = _make_pdf([])  # page with no text
    res = run_pipeline(empty, empty, mode="Revised Tender")
    assert res.records == []
    # Comparison should warn rather than throw.
    assert res.warnings or res.comparison.warnings


# ---------------------------------------------------------------------------
# Scenario 14: invalid supplier profile inputs
# ---------------------------------------------------------------------------
def test_invalid_supplier_profile_rejected():
    with pytest.raises(ValueError):
        validate_supplier_profile(experience_years="not-a-number")
    with pytest.raises(ValueError):
        validate_supplier_profile(annual_turnover=-5)


def test_supplier_profile_zero_means_unknown():
    prof = validate_supplier_profile(experience_years=0, annual_turnover=0,
                                     certificates="ISO 9001\nOHSAS 18001")
    assert prof.experience_years is None
    assert prof.annual_turnover is None
    assert prof.certificates == ["ISO 9001", "OHSAS 18001"]


def test_invalid_profile_does_not_break_pipeline():
    prof = validate_supplier_profile(experience_years=4)
    res = run_pipeline(_make_pdf(ORIG), _make_pdf(REV), mode="Revised Tender",
                       supplier_profile=prof)
    assert res.records
    # A profile below the amended requirement must surface a warning.
    elig = [r for r in res.records if r.category == "Eligibility Change"]
    if elig:
        assert elig[0].supplier_warning


# ---------------------------------------------------------------------------
# Performance / usability
# ---------------------------------------------------------------------------
def test_pipeline_performance_within_bounds(fixture_result):
    # Re-run with timing; the fixture run already happened, but measure once more.
    import time
    t0 = time.perf_counter()
    run_pipeline_on_paths(
        RAW / "fixture_tender_original.pdf", RAW / "fixture_tender_revised.pdf")
    dt = time.perf_counter() - t0
    assert dt < 60.0  # generous bound; real run is a few seconds


def test_analysis_result_has_expected_shape(fixture_result):
    s = fixture_result.summary()
    for key in ("mode", "total_changes", "comparison", "model_used", "warnings"):
        assert key in s
    bundle = build_report_bundle(fixture_result.to_report_dict())
    for key in ("disclaimer", "changes", "summary"):
        assert key in bundle


# ---------------------------------------------------------------------------
# File validation & privacy: uploads never persisted
# ---------------------------------------------------------------------------
def test_uploaded_bytes_never_persisted(tmp_path):
    control = tmp_path / "upload_scratch"
    control.mkdir()
    # Extract via in-memory bytes into a controlled temp dir; the temp
    # PDF must be deleted before the call returns (no permanent storage).
    from src.document_processing.pdf_extractor import extract_from_bytes
    extract_from_bytes(_make_pdf(ORIG), "orig.pdf", tmp_dir=control)
    leftover = {p for p in control.iterdir() if p.suffix == ".pdf"}
    assert not leftover


# ---------------------------------------------------------------------------
# Database security: SQL injection, auth, ownership, cascade
# ---------------------------------------------------------------------------
def test_sql_injection_safe_in_db(tmp_path):
    db = DatabaseManager(tmp_path / "secure.db")
    evil = "'); DROP TABLE analyses; --.pdf"
    db.add_document(evil, "original")
    stored = db._conn.execute(
        "SELECT filename FROM tender_documents WHERE rowid=1").fetchone()[0]
    assert stored == evil  # stored literally, not executed
    # The analyses table must still exist (injection did not run).
    db._conn.execute("SELECT count(*) FROM analyses")
    db.close()


def test_invalid_feedback_label_rejected(tmp_path):
    db = DatabaseManager(tmp_path / "fb.db")
    # Need a change row first.
    res = run_pipeline(_make_pdf(ORIG), _make_pdf(REV), mode="Revised Tender")
    aid = db.save_pipeline_result(
        res.comparison, res.records, "orig.pdf", "rev.pdf")
    first_change = db._conn.execute(
        "SELECT change_id FROM changes WHERE analysis_id=?", (aid,)
    ).fetchone()[0]
    with pytest.raises(DatabaseError_):
        db.add_feedback(first_change, corrected_label="Not A Real Category")
    db.close()


def test_auth_and_ownership_enforced(tmp_path):
    db = DatabaseManager(tmp_path / "own.db")
    alice = db.create_user("alice", "pw123")
    bob = db.create_user("bob", "pw456")
    # Wrong password -> None
    assert db.authenticate("alice", "wrong") is None
    assert db.authenticate("alice", "pw123") == alice

    res = run_pipeline(_make_pdf(ORIG), _make_pdf(REV), mode="Revised Tender")
    aid = db.save_pipeline_result(
        res.comparison, res.records, "orig.pdf", "rev.pdf", user_id=alice)
    # Owner can access.
    assert db.get_analysis(aid, user_id=alice)
    # Another user cannot.
    with pytest.raises(OwnershipError):
        db.get_analysis(aid, user_id=bob)
    # Delete cascades to changes.
    db.delete_analysis(aid, user_id=alice)
    remaining = db._conn.execute(
        "SELECT count(*) FROM changes WHERE analysis_id=?", (aid,)
    ).fetchone()[0]
    assert remaining == 0
    db.close()


def test_consent_flag_recorded(tmp_path):
    db = DatabaseManager(tmp_path / "consent.db")
    res = run_pipeline(_make_pdf(ORIG), _make_pdf(REV), mode="Revised Tender")
    aid = db.create_analysis(
        db.add_document("o.pdf", "original"), db.add_document("a.pdf", "amended"),
        mode="Revised Tender", consent_to_save=0)
    flag = db._conn.execute(
        "SELECT consent_to_save FROM analyses WHERE analysis_id=?", (aid,)
    ).fetchone()[0]
    assert flag == 0
    # No PDF bytes are stored anywhere (only metadata columns exist).
    cols = [c[1] for c in db._conn.execute("PRAGMA table_info(tender_documents)")]
    assert "file_bytes" not in cols and "blob" not in cols
    db.close()


# ---------------------------------------------------------------------------
# Separate measurement: change detection vs classification
# ---------------------------------------------------------------------------
def test_change_detection_evaluated_separately():
    pairs = [
        {"original_text": "Delivery within 45 days.",
         "amended_text": "Delivery within 30 days.", "expected_type": "modified"},
        {"original_text": "EMD Rs. 50,000/-.",
         "amended_text": "EMD Rs. 1,00,000/-.", "expected_type": "modified"},
        {"original_text": "Supply of Ordinary Portland Cement conforming to IS 269.",
         "amended_text": "", "expected_type": "removed"},
        {"original_text": "",
         "amended_text": "Third-party quality inspection certificate is mandatory.", "expected_type": "added"},
        {"original_text": "Unchanged clause stays.",
         "amended_text": "Unchanged clause stays.", "expected_type": "unchanged"},
    ]
    out = ev.evaluate_change_detection(pairs, mode="Revised Tender")
    assert out["spurious_changes"] == 0
    assert out["unchanged_pairs"] == 1
    assert "modified" in out["detected_types"]
    assert "removed" in out["detected_types"]
    assert "added" in out["detected_types"]


def test_classification_on_held_out_data():
    metrics = ev.evaluate_classification()
    assert metrics["n_test"] > 0
    assert metrics["accuracy"] >= 0.90
    assert metrics["macro_f1"] >= 0.90
    assert metrics["important_change_recall"] >= 0.90
    # False alerts must be near zero on clean synthetic held-out data.
    total_false = sum(metrics["false_alerts_per_tender"].values())
    assert total_false == 0
    # Provenance is explicit.
    assert metrics["data_origin"] == "synthetic_demonstration"
