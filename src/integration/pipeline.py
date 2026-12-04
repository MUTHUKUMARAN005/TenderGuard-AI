"""End-to-end pipeline integration (Phase 10).

One function — :func:`run_pipeline` — drives the full FRD pipeline:

    PDF bytes → extract → preprocess → compare → classify →
    impact → explain → report-ready result

It is the single integration point shared by the Streamlit app, the CLI
demos and the test suite, so every caller sees identical behaviour.

Design guarantees (defensive by construction):
- Uploaded bytes are processed **in memory** via
  :func:`extract_from_bytes`; the temporary file is deleted before the
  function returns, so no uploaded PDF is ever persisted (FRD privacy).
- The PDF layer raises typed :class:`PdfProcessingError` subclasses for
  corrupt/encrypted/empty input — never a raw stack trace.
- If no model is trained, the pipeline degrades gracefully to
  comparison-only output (ML category falls back to ``Other Change`` and
  every change is flagged for review), exactly as the FRD alternative
  flow requires.
- Explanations are computed best-effort; a failure there never breaks
  the rest of the analysis.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.document_processing.pdf_extractor import (  # noqa: E402
    PdfProcessingError,
    extract_from_bytes,
)
from src.document_processing.text_preprocessor import (  # noqa: E402
    PreprocessedDocument,
    preprocess_document,
)
from src.comparison.document_comparator import compare_documents  # noqa: E402
from src.impact.recommendation_engine import (  # noqa: E402
    ImpactRecord,
    SupplierProfile,
    analyze_changes,
)
from src.ml.predict import model_available  # noqa: E402
from src.reporting.explainability import Explanation, explain_batch  # noqa: E402


@dataclass
class AnalysisResult:
    """Complete, report-ready output of one analysis run."""

    mode: str
    original_name: str
    amended_name: str
    comparison: Any  # ComparisonResult
    records: list[ImpactRecord]
    explanations: dict[str, Explanation] = field(default_factory=dict)
    supplier_profile: SupplierProfile | None = None
    model_used: bool = True
    warnings: list[str] = field(default_factory=list)

    def to_report_dict(self) -> dict:
        """Shape consumed by ``report_generator.ReportInput.from_analysis``."""
        return {
            "mode": self.mode,
            "original_name": self.original_name,
            "amended_name": self.amended_name,
            "comparison": self.comparison,
            "records": self.records,
            "supplier_profile": self.supplier_profile,
        }

    def summary(self) -> dict:
        return {
            "mode": self.mode,
            "total_changes": len(self.records),
            "comparison": self.comparison.summary,
            "model_used": self.model_used,
            "warnings": list(self.warnings),
        }


def validate_supplier_profile(
    experience_years: Any = None,
    annual_turnover: Any = None,
    certificates: Any = None,
) -> SupplierProfile:
    """Normalise and sanity-check supplier-profile inputs.

    Invalid numeric inputs (non-numeric, negative, or zero) are rejected
    with ``ValueError``; non-positive values are treated as "unknown"
    (``None``) rather than as a false eligibility pass — the impact rules
    then emit an "unknown" warning instead of claiming eligibility.

    ``certificates`` may be a list, tuple or newline/comma-separated text.
    """
    def _num(value, field: str) -> float | None:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            fv = float(value)
        elif isinstance(value, str):
            s = value.strip().replace(",", "").replace("₹", "").replace("Rs", "")
            s = s.strip()
            if s == "":
                return None
            try:
                fv = float(s)
            except ValueError:
                raise ValueError(f"{field} must be a number, got {value!r}")
        else:
            raise ValueError(f"{field} must be a number or string, got {type(value).__name__}")
        if fv < 0:
            raise ValueError(f"{field} cannot be negative, got {fv}")
        # Zero (or negligible) means "not stated" -> unknown, not a pass.
        return None if fv == 0 else fv

    if certificates is None:
        certs: list[str] = []
    elif isinstance(certificates, str):
        certs = [c.strip() for c in certificates.replace(",", "\n").splitlines() if c.strip()]
    else:
        certs = [str(c).strip() for c in certificates if str(c).strip()]

    return SupplierProfile(
        experience_years=_num(experience_years, "experience_years"),
        annual_turnover=_num(annual_turnover, "annual_turnover"),
        certificates=certs,
    )


def _compute_explanations(records: list[ImpactRecord], use: bool) -> dict[str, Explanation]:
    if not use or not records:
        return {}
    try:
        pairs = [(r.original_text, r.amended_text) for r in records]
        exps = explain_batch(pairs)
        return {r.change_id: e for r, e in zip(records, exps)}
    except Exception:
        # Explanation is a non-critical enhancement; never break the run.
        return {}


def run_pipeline(
    original_bytes: bytes,
    amended_bytes: bytes,
    mode: str = "Revised Tender",
    original_filename: str = "original.pdf",
    amended_filename: str = "amended.pdf",
    supplier_profile: SupplierProfile | None = None,
    use_ml: bool | None = None,
    include_explanations: bool = True,
    use_ocr: bool = False,
) -> AnalysisResult:
    """Run the entire pipeline on in-memory PDF bytes.

    Parameters
    ----------
    use_ml:
        Force ML on/off. When ``None`` (default), ML is used only if a
        trained model is available; otherwise the run degrades gracefully.
    include_explanations:
        Compute per-change explainability (skipped automatically when no
        model exists).

    Returns an :class:`AnalysisResult`. Raises :class:`PdfProcessingError`
    for invalid/corrupt/encrypted PDF input. Uploaded bytes are never
    written to disk permanently.
    """
    # Stage 1–2: extraction (in-memory; temp file auto-deleted).
    orig_result = extract_from_bytes(original_bytes, original_filename, use_ocr=use_ocr)
    amend_result = extract_from_bytes(amended_bytes, amended_filename, use_ocr=use_ocr)
    warnings = list(orig_result.warnings) + list(amend_result.warnings)
    if orig_result.is_scanned or amend_result.is_scanned:
        warnings.append(
            "One or both documents appear scanned; extracted text may be incomplete."
        )

    # Stage 3: preprocessing / segmentation.
    original: PreprocessedDocument = preprocess_document(orig_result)
    amended: PreprocessedDocument = preprocess_document(amend_result)

    # Stage 4: comparison (change detection).
    comparison = compare_documents(original, amended, mode=mode)

    # Stage 5: ML classification + Stage 6: business impact.
    ml = use_ml if use_ml is not None else model_available()
    records = analyze_changes(comparison.changes, profile=supplier_profile, use_ml=ml)

    # Stage 7–8: explainability + (lazy) reporting inputs.
    explanations = _compute_explanations(records, include_explanations and ml)

    return AnalysisResult(
        mode=mode,
        original_name=original_filename,
        amended_name=amended_filename,
        comparison=comparison,
        records=records,
        explanations=explanations,
        supplier_profile=supplier_profile,
        model_used=ml,
        warnings=warnings + list(comparison.warnings),
    )


def run_pipeline_on_paths(
    original_path: str | Path,
    amended_path: str | Path,
    mode: str = "Revised Tender",
    supplier_profile: SupplierProfile | None = None,
    **kwargs,
) -> AnalysisResult:
    """Convenience wrapper that reads two PDF files from disk."""
    original_bytes = Path(original_path).read_bytes()
    amended_bytes = Path(amended_path).read_bytes()
    return run_pipeline(
        original_bytes,
        amended_bytes,
        mode=mode,
        original_filename=Path(original_path).name,
        amended_filename=Path(amended_path).name,
        supplier_profile=supplier_profile,
        **kwargs,
    )
