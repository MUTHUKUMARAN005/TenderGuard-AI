"""Phase 4 tests — document comparison engine.

Run:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.comparison.document_comparator import (  # noqa: E402
    build_clause_units,
    compare_documents,
)
from src.document_processing.pdf_extractor import extract_text_from_pdf  # noqa: E402
from src.document_processing.text_preprocessor import preprocess_document  # noqa: E402

RAW = config.DATA_RAW_DIR


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures():
    needed = [
        "fixture_tender_original.pdf",
        "fixture_tender_revised.pdf",
        "fixture_corrigendum.pdf",
    ]
    if not all((RAW / n).exists() for n in needed):
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        import generate_fixture_pdfs
        generate_fixture_pdfs.main()


def _load(name: str):
    return preprocess_document(extract_text_from_pdf(RAW / name))


@pytest.fixture(scope="module")
def original():
    return _load("fixture_tender_original.pdf")


@pytest.fixture(scope="module")
def revised():
    return _load("fixture_tender_revised.pdf")


@pytest.fixture(scope="module")
def corrigendum():
    return _load("fixture_corrigendum.pdf")


# --- Clause units ---------------------------------------------------------
def test_clause_units_have_refs_and_pages(original):
    units = build_clause_units(original)
    assert len(units) >= 6
    refs = [u.clause_ref for u in units if u.clause_ref]
    assert "Clause 1.1" in refs
    assert all(u.page_number >= 1 for u in units)


# --- Revised-tender mode ----------------------------------------------------
def test_revised_mode_detects_modified_clauses(original, revised):
    result = compare_documents(original, revised, mode="Revised Tender")
    s = result.summary
    assert s["modified"] >= 3  # deadline, EMD, eligibility (+ docs)
    assert s["total_changes"] >= 3
    # Every change record has the FRD-required fields.
    for c in result.changes:
        assert c.change_id.startswith("CHG-")
        assert c.change_type in ("added", "removed", "modified")
        assert isinstance(c.review_required, bool)
        assert c.original_text or c.amended_text


def test_revised_mode_deadline_change_has_dates(original, revised):
    result = compare_documents(original, revised, mode="Revised Tender")
    deadline = [
        c for c in result.changes
        if "15-01-2026" in c.old_dates and "30-01-2026" in c.new_dates
    ]
    assert deadline, "Deadline change with old/new dates not found"
    assert deadline[0].original_page == 3
    assert deadline[0].amended_page == 3


def test_revised_mode_emd_change_has_amounts(original, revised):
    result = compare_documents(original, revised, mode="Revised Tender")
    emd = [
        c for c in result.changes
        if any("50,000" in a for a in c.old_amounts)
        and any("1,00,000" in a for a in c.new_amounts)
    ]
    assert emd, "EMD change with old/new amounts not found"


def test_identical_documents_have_no_changes(original):
    result = compare_documents(original, original, mode="Revised Tender")
    assert result.summary["total_changes"] == 0
    assert result.summary["unchanged"] >= 6


# --- Corrigendum mode -------------------------------------------------------
def test_corrigendum_mode_never_reports_removals(original, corrigendum):
    result = compare_documents(
        original, corrigendum, mode="Standalone Corrigendum"
    )
    assert result.summary["removed"] == 0
    assert result.summary["not_mentioned_in_corrigendum"] >= 3
    assert result.summary["modified"] >= 1


def test_corrigendum_matches_amended_clauses(original, corrigendum):
    result = compare_documents(
        original, corrigendum, mode="Standalone Corrigendum"
    )
    texts = " ".join(c.amended_text for c in result.changes)
    assert "30-01-2026" in texts  # deadline amendment present
    assert "1,00,000" in texts    # EMD amendment present


# --- Guards -----------------------------------------------------------------
def test_invalid_mode_rejected(original, revised):
    with pytest.raises(ValueError):
        compare_documents(original, revised, mode="Bogus Mode")


def test_result_is_json_serialisable(original, revised):
    import json
    result = compare_documents(original, revised, mode="Revised Tender")
    payload = json.dumps(result.to_dict())
    assert "CHG-" in payload
