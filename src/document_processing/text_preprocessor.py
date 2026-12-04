"""NLP text preprocessing for extracted tender text (Phase 3).

Pipeline per page / document:
1. Unicode normalization (NFKC) — full-width digits, ligatures etc.
   become ASCII; numbers, dates, negations and money survive.
2. Whitespace cleanup — collapse runs, fix hyphenated line breaks.
3. Paragraph segmentation — split on blank lines / clause boundaries.
4. Sentence segmentation — abbreviation-aware (``Rs.``, ``No.`` …).
5. Clause & section reference detection — ``Clause 5.2``, ``Section 3``,
   ``5.2.1``, ``(a)``, ``Annexure II`` … preserved as metadata.
6. Value preservation helpers — extract dates and INR amounts so
   downstream impact rules (Phase 6) can compare old vs new values.

All functions are pure (no I/O) and unit-testable. Nothing here discards
text: segmentation only *adds* structure.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.document_processing.pdf_extractor import ExtractionResult  # noqa: E402

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------
_QUOTE_MAP = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u00a0": " ", "\ufb01": "fi",
        "\ufb02": "fl",
    }
)
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n\s*\n")

# Dates: DD-MM-YYYY, DD/MM/YYYY, DD.MM.YYYY, "15 January 2026",
# "15-Jan-2026", "Jan 15, 2026".
_DATE_PATTERNS = [
    re.compile(r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b"),
    re.compile(
        r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"[a-z]*\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"[a-z]*\s+\d{1,2},?\s+\d{4}\b",
        re.IGNORECASE,
    ),
]

# INR amounts: Rs. 2,50,000/- | ₹1,00,000 | Rs 50000 | INR 2.5 lakh
_AMOUNT_RE = re.compile(
    r"(?:Rs\.?|₹|INR)\s*[\d,]+(?:\.\d+)?\s*(?:/-|lakh|crore)?",
    re.IGNORECASE,
)

# Clause / section references.
_CLAUSE_RE = re.compile(
    r"\b(?:Clause|Section|Para(?:graph)?|Annexure|Appendix|Schedule|"
    r"Item|Sub-?clause)\s+([A-Za-z0-9][A-Za-z0-9.\-]*)",
    re.IGNORECASE,
)
_NUMBERED_CLAUSE_RE = re.compile(r"^\s*(\d+(?:\.\d+){1,3})\s+")
_LETTER_CLAUSE_RE = re.compile(r"^\s*\(([a-z])\)\s+")

# Sentence split: end punctuation followed by space + capital/digit/quote.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
# Abbreviations that must NOT end a sentence.
_ABBREV_RE = re.compile(
    r"\b(?:Rs|No|Fig|Sec|St|Mr|Mrs|Dr|vs|etc|approx|dept|govt)\.\s+",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
def normalize_unicode(text: str) -> str:
    """NFKC-normalize and canonicalise quotes/dashes/spaces."""
    s = unicodedata.normalize("NFKC", text or "")
    return s.translate(_QUOTE_MAP)


def clean_whitespace(text: str) -> str:
    """Collapse whitespace; rejoin hyphenated line breaks (``sub-\nmission``
    → ``submission``). Preserves paragraph breaks (blank lines)."""
    s = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    s = _MULTI_SPACE_RE.sub(" ", s)
    s = _BLANK_LINES_RE.sub("\n\n", s)
    return s.strip()


def normalize_text(text: str) -> str:
    """Full normalization: Unicode + whitespace. Values preserved."""
    return clean_whitespace(normalize_unicode(text))


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def split_paragraphs(text: str) -> list[str]:
    """Split normalized text into paragraphs on blank lines."""
    return [p.strip() for p in _BLANK_LINES_RE.split(text) if p.strip()]


def split_sentences(paragraph: str) -> list[str]:
    """Split one paragraph into sentences (abbreviation-aware).

    Abbreviations like ``Rs.`` are protected before splitting, then
    restored, so ``Rs. 50000/- is payable.`` stays one sentence.
    """
    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\x00"), paragraph)
    parts = _SENTENCE_SPLIT_RE.split(protected)
    return [p.replace("\x00", ".").strip() for p in parts if p.strip()]


def detect_clause_refs(text: str) -> list[str]:
    """Return clause/section references found in text, in order."""
    refs: list[str] = []
    for m in _CLAUSE_RE.finditer(text):
        refs.append(m.group(0).strip())
    for line in text.splitlines():
        m = _NUMBERED_CLAUSE_RE.match(line)
        if m:
            refs.append(m.group(1))
        m2 = _LETTER_CLAUSE_RE.match(line)
        if m2:
            refs.append(f"({m2.group(1)})")
    return refs


# ---------------------------------------------------------------------------
# Value preservation helpers (used by Phase 6 impact rules)
# ---------------------------------------------------------------------------
def extract_dates(text: str) -> list[str]:
    """Extract date strings in document order (deduplicated)."""
    found: list[tuple[int, str]] = []
    for pattern in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            found.append((m.start(), m.group(0)))
    found.sort()
    seen: list[str] = []
    for _, value in found:
        if value not in seen:
            seen.append(value)
    return seen


def extract_amounts(text: str) -> list[str]:
    """Extract INR amount strings in document order (deduplicated)."""
    seen: list[str] = []
    for m in _AMOUNT_RE.finditer(text):
        value = m.group(0).strip()
        if value not in seen:
            seen.append(value)
    return seen


# ---------------------------------------------------------------------------
# Structured preprocessing output
# ---------------------------------------------------------------------------
@dataclass
class PreprocessedPage:
    page_number: int
    normalized_text: str
    paragraphs: list[str]
    sentences: list[str]
    clause_refs: list[str]
    dates: list[str]
    amounts: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PreprocessedDocument:
    document_name: str
    pages: list[PreprocessedPage]
    extraction_warnings: list[str] = field(default_factory=list)

    @property
    def all_sentences(self) -> list[str]:
        return [s for page in self.pages for s in page.sentences]

    @property
    def all_clause_refs(self) -> list[str]:
        return [r for page in self.pages for r in page.clause_refs]

    def to_dict(self) -> dict:
        return {
            "document_name": self.document_name,
            "pages": [p.to_dict() for p in self.pages],
            "extraction_warnings": list(self.extraction_warnings),
            "total_sentences": len(self.all_sentences),
            "total_clause_refs": len(self.all_clause_refs),
        }


def preprocess_page(page_number: int, raw_text: str) -> PreprocessedPage:
    """Normalize + segment one page of extracted text."""
    normalized = normalize_text(raw_text)
    paragraphs = split_paragraphs(normalized)
    sentences: list[str] = []
    for para in paragraphs:
        sentences.extend(split_sentences(para))
    return PreprocessedPage(
        page_number=page_number,
        normalized_text=normalized,
        paragraphs=paragraphs,
        sentences=sentences,
        clause_refs=detect_clause_refs(normalized),
        dates=extract_dates(normalized),
        amounts=extract_amounts(normalized),
    )


def preprocess_document(result: ExtractionResult) -> PreprocessedDocument:
    """Preprocess every page of an :class:`ExtractionResult`."""
    pages = [
        preprocess_page(p.page_number, p.text) for p in result.pages
    ]
    return PreprocessedDocument(
        document_name=result.document_name,
        pages=pages,
        extraction_warnings=list(result.warnings),
    )
