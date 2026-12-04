"""Phase 3 tests — PDF extraction and text preprocessing.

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
from src.document_processing.pdf_extractor import (  # noqa: E402
    EncryptedPdfError,
    InvalidPdfError,
    PdfNotFoundError,
    PdfTooLargeError,
    extract_text_from_pdf,
    validate_pdf,
)
from src.document_processing.text_preprocessor import (  # noqa: E402
    extract_amounts,
    extract_dates,
    normalize_text,
    preprocess_document,
    split_sentences,
)

RAW = config.DATA_RAW_DIR


@pytest.fixture(scope="module", autouse=True)
def ensure_fixtures():
    needed = [
        "fixture_tender_original.pdf",
        "fixture_tender_revised.pdf",
        "fixture_corrigendum.pdf",
        "fixture_scanned.pdf",
    ]
    if not all((RAW / n).exists() for n in needed):
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        import generate_fixture_pdfs
        generate_fixture_pdfs.main()


# --- Validation ---------------------------------------------------------
def test_validate_missing_file():
    with pytest.raises(PdfNotFoundError):
        validate_pdf(RAW / "does_not_exist.pdf")


def test_validate_non_pdf(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    with pytest.raises(InvalidPdfError):
        validate_pdf(bad)


def test_validate_size_limit():
    with pytest.raises(PdfTooLargeError):
        validate_pdf(RAW / "fixture_tender_original.pdf", max_size_mb=0)


def test_validate_page_limit():
    with pytest.raises(PdfTooLargeError):
        validate_pdf(RAW / "fixture_tender_original.pdf", max_pages=1)


def test_validate_encrypted(tmp_path):
    from pypdf import PdfWriter
    enc = tmp_path / "locked.pdf"
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    writer.encrypt("secret")
    with open(enc, "wb") as fh:
        writer.write(fh)
    with pytest.raises(EncryptedPdfError):
        validate_pdf(enc)


def test_validate_ok():
    info = validate_pdf(RAW / "fixture_tender_original.pdf")
    assert info.page_count == 3
    assert info.filename == "fixture_tender_original.pdf"
    assert info.size_bytes > 0


# --- Extraction -----------------------------------------------------------
def test_extract_pagewise_and_headers_removed():
    result = extract_text_from_pdf(RAW / "fixture_tender_original.pdf")
    assert len(result.pages) == 3
    assert result.total_chars > 500
    # Repeated header line must have been stripped from page text.
    assert "Tamil Nadu Public Works Department" not in result.pages[0].text
    assert any("header/footer" in w.lower() for w in result.warnings)
    # JSON-compatible output.
    d = result.to_dict()
    assert d["document_name"] == "fixture_tender_original.pdf"
    assert len(d["pages"]) == 3


def test_extract_preserves_dates_and_amounts():
    result = extract_text_from_pdf(RAW / "fixture_tender_original.pdf")
    full = result.full_text
    assert "15-01-2026" in full
    assert "Rs. 50,000/-" in full
    assert "Rs. 10,00,000/-" in full


def test_scanned_pdf_detected():
    result = extract_text_from_pdf(RAW / "fixture_scanned.pdf")
    assert result.is_scanned is True
    assert result.total_chars < 50
    assert any("scanned" in w.lower() for w in result.warnings)
    assert all(p.is_low_text for p in result.pages)


def test_corrigendum_extracts():
    result = extract_text_from_pdf(RAW / "fixture_corrigendum.pdf")
    assert result.info.page_count == 1
    assert "CORRIGENDUM" in result.full_text


# --- Preprocessing --------------------------------------------------------
def test_normalize_preserves_values():
    out = normalize_text("EMD is Rs. 2,50,000/-  by 30-01-2026.  NOT accepted.")
    assert "2,50,000" in out
    assert "30-01-2026" in out
    assert "NOT" in out


def test_sentence_split_abbreviation_aware():
    sentences = split_sentences("EMD is Rs. 50000/- payable. Bids close on 30-01-2026.")
    assert len(sentences) == 2
    assert "Rs. 50000/-" in sentences[0]


def test_extract_dates_and_amounts():
    text = "Bids close on 15-01-2026. EMD is Rs. 50,000/- and fee Rs. 1,000/-."
    assert extract_dates(text) == ["15-01-2026"]
    assert extract_amounts(text) == ["Rs. 50,000/-", "Rs. 1,000/-"]


def test_preprocess_document_clauses():
    result = extract_text_from_pdf(RAW / "fixture_tender_original.pdf")
    doc = preprocess_document(result)
    assert "Clause 1.1" in doc.all_clause_refs
    assert "Clause 3.2" in doc.all_clause_refs
    assert len(doc.all_sentences) > 5
    # Dates/amounts surfaced per page for Phase 6 impact rules.
    all_dates = [d for p in doc.pages for d in p.dates]
    assert "15-01-2026" in all_dates
