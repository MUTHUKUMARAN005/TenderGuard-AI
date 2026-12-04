"""PDF validation and page-wise text extraction (Phase 3).

Uses :mod:`pypdf` to extract text from original tender PDFs, revised
tender PDFs and standalone corrigendum documents.

Features
--------
- File validation: existence, ``.pdf`` extension, size limit, page limit,
  readability, encryption detection (FR-02).
- Page-wise extraction preserving document name and page numbers (FR-03).
- Repeated header/footer detection and removal (configurable).
- Scanned-PDF detection: pages with near-zero extractable text are
  flagged; extraction warnings are returned, never silently discarded
  (FR-04, FR-05).
- Optional local OCR via Tesseract (``pytesseract`` + ``pdf2image``)
  when installed — no paid API is ever required.
- Structured, JSON-compatible output via :meth:`ExtractionResult.to_dict`.

All errors raise typed exceptions (subclasses of
:class:`PdfProcessingError`) so the Streamlit layer can show meaningful
messages without stack traces (NFR-03, NFR-04).
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

# A page with fewer extractable characters than this is treated as
# low-text / potentially scanned (FR-04).
MIN_CHARS_PER_PAGE = 50
# A line appearing on more than this fraction of pages is a header/footer.
HEADER_FOOTER_PAGE_FRACTION = 0.5


# ---------------------------------------------------------------------------
# Typed errors
# ---------------------------------------------------------------------------
class PdfProcessingError(Exception):
    """Base class for all PDF processing failures."""


class PdfNotFoundError(PdfProcessingError):
    """The file does not exist."""


class InvalidPdfError(PdfProcessingError):
    """The file is not a readable PDF (bad signature / corrupt)."""


class EncryptedPdfError(PdfProcessingError):
    """The PDF is password-protected."""


class PdfTooLargeError(PdfProcessingError):
    """The PDF exceeds the configured size or page limit."""


class ScannedPdfError(PdfProcessingError):
    """The PDF appears scanned and OCR was requested but unavailable."""


# ---------------------------------------------------------------------------
# Structured records
# ---------------------------------------------------------------------------
@dataclass
class PdfInfo:
    """Validated PDF metadata."""

    filename: str
    path: str
    size_bytes: int
    page_count: int
    is_encrypted: bool


@dataclass
class PageRecord:
    """Extraction result for a single page."""

    page_number: int  # 1-based
    text: str
    char_count: int
    word_count: int
    is_low_text: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ExtractionResult:
    """Full extraction result for one document (JSON-compatible)."""

    document_name: str
    info: PdfInfo
    pages: list[PageRecord]
    warnings: list[str] = field(default_factory=list)
    is_scanned: bool = False
    ocr_used: bool = False
    headers_footers_removed: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """All page texts joined with page markers."""
        return "\n\n".join(
            f"[Page {p.page_number}]\n{p.text}" for p in self.pages
        )

    @property
    def total_chars(self) -> int:
        return sum(p.char_count for p in self.pages)

    def to_dict(self) -> dict:
        return {
            "document_name": self.document_name,
            "info": asdict(self.info),
            "pages": [p.to_dict() for p in self.pages],
            "warnings": list(self.warnings),
            "is_scanned": self.is_scanned,
            "ocr_used": self.ocr_used,
            "headers_footers_removed": list(self.headers_footers_removed),
            "total_chars": self.total_chars,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_pdf(
    path: str | Path,
    max_size_mb: int | None = None,
    max_pages: int | None = None,
) -> PdfInfo:
    """Validate a PDF file and return its metadata.

    Raises a typed :class:`PdfProcessingError` subclass with a
    user-facing message on any failure.
    """
    from pypdf import PdfReader

    max_size_mb = config.MAX_FILE_SIZE_MB if max_size_mb is None else max_size_mb
    max_pages = config.MAX_PAGES_PER_DOCUMENT if max_pages is None else max_pages

    p = Path(path)
    if not p.exists():
        raise PdfNotFoundError(f"File not found: {p}")
    if p.suffix.lower() not in config.ALLOWED_EXTENSIONS:
        raise InvalidPdfError(
            f"Only PDF files are accepted (got '{p.suffix or 'no extension'}')."
        )

    size_bytes = p.stat().st_size
    if size_bytes > max_size_mb * 1024 * 1024:
        raise PdfTooLargeError(
            f"File size {size_bytes / (1024 * 1024):.1f} MB exceeds the "
            f"{max_size_mb} MB limit."
        )
    if size_bytes == 0:
        raise InvalidPdfError("File is empty (0 bytes).")

    # PDF signature check (%PDF header within first 1024 bytes).
    with p.open("rb") as fh:
        header = fh.read(1024)
    if b"%PDF" not in header:
        raise InvalidPdfError(
            "File does not have a valid PDF signature; it may be corrupt "
            "or not a PDF at all."
        )

    try:
        reader = PdfReader(str(p))
    except Exception as exc:  # pypdf raises various low-level errors
        raise InvalidPdfError(f"Could not read PDF: {exc}") from exc

    if reader.is_encrypted:
        raise EncryptedPdfError(
            "PDF is password-protected. Please upload an unprotected copy."
        )

    page_count = len(reader.pages)
    if page_count == 0:
        raise InvalidPdfError("PDF contains no pages.")
    if page_count > max_pages:
        raise PdfTooLargeError(
            f"PDF has {page_count} pages, exceeding the {max_pages}-page limit."
        )

    return PdfInfo(
        filename=p.name,
        path=str(p.resolve()),
        size_bytes=size_bytes,
        page_count=page_count,
        is_encrypted=False,
    )


# ---------------------------------------------------------------------------
# Header / footer detection
# ---------------------------------------------------------------------------
_DIGITS_RE = re.compile(r"\d+")


def _detect_repeated_lines(
    page_texts: list[str], fraction: float = HEADER_FOOTER_PAGE_FRACTION
) -> list[str]:
    """Return lines that repeat on more than ``fraction`` of pages.

    Digit-normalized matching catches page-number footers such as
    ``Page 1 of 3`` / ``Page 2 of 3`` (identical after digits → ``#``).
    Returns the *normalized* patterns; callers match lines by the same
    normalization.
    """
    if len(page_texts) < 3:
        return []
    threshold = max(2, int(len(page_texts) * fraction))
    counts: dict[str, int] = {}
    for text in page_texts:
        seen_on_page = {
            _DIGITS_RE.sub("#", ln.strip())
            for ln in text.splitlines()
            if ln.strip()
        }
        for line in seen_on_page:
            counts[line] = counts.get(line, 0) + 1
    repeated = [ln for ln, c in counts.items() if c >= threshold]
    return sorted(repeated, key=len, reverse=True)


def _strip_lines(text: str, patterns_to_strip: set[str]) -> str:
    kept = [
        ln
        for ln in text.splitlines()
        if _DIGITS_RE.sub("#", ln.strip()) not in patterns_to_strip
    ]
    return "\n".join(kept).strip()


# ---------------------------------------------------------------------------
# Optional OCR (local Tesseract only — no paid API)
# ---------------------------------------------------------------------------
def _ocr_available() -> bool:
    try:
        import pytesseract  # noqa: F401
        import pdf2image  # noqa: F401
        return True
    except ImportError:
        return False


def _ocr_pages(path: Path) -> list[str]:
    """OCR every page with local Tesseract. Raises ScannedPdfError if
    the OCR stack is not installed."""
    if not _ocr_available():
        raise ScannedPdfError(
            "This PDF appears to be scanned (no extractable text). "
            "OCR requires the optional packages 'pytesseract' and "
            "'pdf2image' plus the Tesseract binary installed locally. "
            "Alternatively, upload a text-based PDF or enter the clause "
            "text manually."
        )
    import pdf2image
    import pytesseract

    images = pdf2image.convert_from_path(str(path))
    return [pytesseract.image_to_string(img) for img in images]


# ---------------------------------------------------------------------------
# Main extraction entry point
# ---------------------------------------------------------------------------
def extract_text_from_pdf(
    path: str | Path,
    use_ocr: bool = False,
    remove_headers_footers: bool = True,
    max_size_mb: int | None = None,
    max_pages: int | None = None,
) -> ExtractionResult:
    """Validate and extract text page-by-page from a PDF.

    Parameters
    ----------
    path:
        Path to the PDF (original tender, revised tender or corrigendum).
    use_ocr:
        If True and the PDF looks scanned, run local Tesseract OCR.
    remove_headers_footers:
        Strip lines repeated across most pages (page headers/footers).

    Returns an :class:`ExtractionResult`. Low-text pages are flagged in
    ``warnings`` — text is never silently discarded.
    """
    from pypdf import PdfReader

    info = validate_pdf(path, max_size_mb=max_size_mb, max_pages=max_pages)
    p = Path(path)
    reader = PdfReader(str(p))

    raw_texts: list[str] = []
    for page in reader.pages:
        try:
            raw_texts.append(page.extract_text() or "")
        except Exception:
            raw_texts.append("")

    warnings: list[str] = []
    ocr_used = False

    # --- Scanned detection ---------------------------------------------
    avg_chars = (
        sum(len(t) for t in raw_texts) / len(raw_texts) if raw_texts else 0
    )
    is_scanned = avg_chars < MIN_CHARS_PER_PAGE
    if is_scanned:
        warnings.append(
            f"Document appears scanned: average {avg_chars:.0f} extractable "
            f"characters per page (threshold {MIN_CHARS_PER_PAGE}). "
            "Text extraction may be incomplete."
        )
        if use_ocr:
            raw_texts = _ocr_pages(p)
            ocr_used = True
            warnings.append("Local Tesseract OCR was applied to all pages.")
            is_scanned = False  # OCR produced text; flag cleared.

    # --- Header/footer removal ------------------------------------------
    headers_footers_removed: list[str] = []
    if remove_headers_footers and not ocr_used:
        repeated = _detect_repeated_lines(raw_texts)
        if repeated:
            strip_set = set(repeated)
            raw_texts = [_strip_lines(t, strip_set) for t in raw_texts]
            headers_footers_removed = repeated
            warnings.append(
                f"Removed {len(repeated)} repeated header/footer line(s) "
                "appearing on most pages."
            )

    # --- Build page records ----------------------------------------------
    pages: list[PageRecord] = []
    for idx, text in enumerate(raw_texts, start=1):
        cleaned = text.strip()
        page_warnings: list[str] = []
        is_low = len(cleaned) < MIN_CHARS_PER_PAGE
        if is_low:
            page_warnings.append(
                f"Page {idx} has very little extractable text "
                f"({len(cleaned)} chars) — may be scanned or blank."
            )
            warnings.append(
                f"Page {idx}: low extractable text ({len(cleaned)} chars)."
            )
        pages.append(
            PageRecord(
                page_number=idx,
                text=cleaned,
                char_count=len(cleaned),
                word_count=len(cleaned.split()) if cleaned else 0,
                is_low_text=is_low,
                warnings=page_warnings,
            )
        )

    if not any(pg.char_count > 0 for pg in pages):
        warnings.append(
            "No text could be extracted from any page. The document may "
            "be image-only; OCR or manual entry is required."
        )

    return ExtractionResult(
        document_name=info.filename,
        info=info,
        pages=pages,
        warnings=warnings,
        is_scanned=is_scanned,
        ocr_used=ocr_used,
        headers_footers_removed=headers_footers_removed,
    )


def extract_from_bytes(
    data: bytes,
    filename: str,
    tmp_dir: str | Path | None = None,
    **kwargs,
) -> ExtractionResult:
    """Extract from in-memory PDF bytes (e.g. Streamlit uploads).

    Writes to a temporary file, extracts, then deletes it. Uploaded
    files are never persisted beyond the call (FRD privacy default).
    """
    import tempfile

    tmp_dir = Path(tmp_dir) if tmp_dir else Path(tempfile.gettempdir())
    tmp_path = tmp_dir / f"tender_guard_upload_{filename}"
    try:
        tmp_path.write_bytes(data)
        return extract_text_from_pdf(tmp_path, **kwargs)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
