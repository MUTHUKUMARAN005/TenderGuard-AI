"""Phase 6 tests — impact rules, recommendations, profile checks.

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
from src.impact.impact_analyzer import (  # noqa: E402
    assess_impact,
    format_inr,
    parse_first_amount,
    parse_first_date,
)
from src.impact.recommendation_engine import (  # noqa: E402
    SupplierProfile,
    analyze_change,
    analyze_changes,
)


# --- Value parsing ---------------------------------------------------------
def test_parse_date_and_amount():
    assert parse_first_date("Bids close on 15-01-2026.").isoformat() == "2026-01-15"
    assert parse_first_amount("EMD is Rs. 2,50,000/- payable.") == 250000.0
    assert format_inr(250000) == "Rs. 2,50,000/-"


# --- Deadline rules (direction + magnitude) ---------------------------------
def test_shortened_deadline_is_critical():
    a = assess_impact(
        "Deadline Change",
        "The last date for submission of bids is 30-01-2026.",
        "The last date for submission of bids is 15-01-2026.",
    )
    assert a.priority == "Critical"
    assert a.rule_id == "DL-SHORTEN"
    assert "15 day" in a.rationale


def test_extended_deadline_is_medium():
    a = assess_impact(
        "Deadline Change",
        "The last date for submission of bids is 15-01-2026.",
        "The last date for submission of bids is extended to 30-01-2026.",
    )
    assert a.priority == "Medium"
    assert a.rule_id == "DL-EXTEND"


# --- Eligibility / financial direction ---------------------------------------
def test_experience_increase_is_high():
    a = assess_impact(
        "Eligibility Change",
        "The bidder should have 3 years of experience.",
        "The bidder should have 5 years of experience.",
    )
    assert a.priority == "High"
    assert a.rule_id == "EL-EXP-UP"


def test_emd_increase_is_high():
    a = assess_impact(
        "Financial Change",
        "The EMD is Rs. 50,000/-.",
        "The EMD is revised to Rs. 1,00,000/-.",
    )
    assert a.priority == "High"
    assert "1,00,000" in a.rationale


def test_new_certificate_is_high():
    a = assess_impact(
        "Document Requirement Change",
        "Submission of the ISO certificate is optional.",
        "Submission of the ISO certificate is mandatory.",
    )
    assert a.priority == "High"
    assert a.rule_id == "DOC-NEW-REQ"


def test_contract_shortening_is_high():
    a = assess_impact(
        "Contract Condition Change",
        "The contract period is 12 months.",
        "The contract period is revised to 6 months.",
    )
    assert a.priority == "High"
    assert a.rule_id == "CON-DUR-DOWN"


# --- Confidence kept separate from priority -----------------------------------
def test_confidence_separate_from_priority():
    record = analyze_change(
        change_id="CHG-0001",
        category="Other Change",
        confidence=0.99,  # very confident, but low business priority
        original_text="The contact person is the Executive Engineer.",
        amended_text="The contact person is the Superintending Engineer.",
    )
    assert record.confidence == 0.99
    assert record.priority == "Low"
    assert record.action  # recommendation always present


# --- Supplier profile ---------------------------------------------------------
def test_profile_below_requirement_warns():
    profile = SupplierProfile(experience_years=2, annual_turnover=500_000)
    record = analyze_change(
        change_id="CHG-0002",
        category="Eligibility Change",
        confidence=0.9,
        original_text="The bidder should have 3 years of experience.",
        amended_text="The bidder should have 5 years of experience.",
        profile=profile,
    )
    assert "BELOW" in record.supplier_warning
    assert record.review_required is True


def test_profile_meets_requirement_no_guarantee_claim():
    profile = SupplierProfile(experience_years=10, annual_turnover=5_000_000)
    record = analyze_change(
        change_id="CHG-0003",
        category="Eligibility Change",
        confidence=0.9,
        original_text="The bidder should have 3 years of experience.",
        amended_text="The bidder should have 5 years of experience.",
        profile=profile,
    )
    assert "appears to meet" in record.supplier_warning
    assert "guarantee" not in record.supplier_warning.lower()


def test_missing_profile_value_is_unknown():
    profile = SupplierProfile(experience_years=None)
    record = analyze_change(
        change_id="CHG-0004",
        category="Eligibility Change",
        confidence=0.9,
        original_text="The bidder should have 3 years of experience.",
        amended_text="The bidder should have 5 years of experience.",
        profile=profile,
    )
    assert "unknown" in record.supplier_warning


# --- End-to-end with comparison engine -----------------------------------------
def test_end_to_end_fixture_pipeline():
    from src.comparison.document_comparator import compare_documents
    from src.document_processing.pdf_extractor import extract_text_from_pdf
    from src.document_processing.text_preprocessor import preprocess_document

    raw = config.DATA_RAW_DIR
    original = preprocess_document(
        extract_text_from_pdf(raw / "fixture_tender_original.pdf")
    )
    revised = preprocess_document(
        extract_text_from_pdf(raw / "fixture_tender_revised.pdf")
    )
    comparison = compare_documents(original, revised, mode="Revised Tender")
    records = analyze_changes(comparison.changes)
    assert len(records) == len(comparison.changes)
    for r in records:
        assert r.priority in config.IMPACT_PRIORITIES
        assert r.action
        assert r.rationale
        assert r.original_text or r.amended_text
    # The deadline extension in the fixture must be Medium, not Critical.
    deadline = [r for r in records if r.category == "Deadline Change"]
    assert deadline and deadline[0].priority == "Medium"
