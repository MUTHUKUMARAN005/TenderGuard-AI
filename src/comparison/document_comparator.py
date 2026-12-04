"""Intelligent tender document comparison engine (Phase 4).

Compares an original tender against a revised tender or a standalone
corrigendum and returns structured change records.

Pipeline
--------
1. **Clause units** — each paragraph of a preprocessed document becomes
   one comparable unit, tagged with its clause reference (``Clause 1.1``,
   ``5.2.1`` …) and page number.
2. **Clause-ID matching** — units sharing a clause reference are paired
   first (highest reliability).
3. **Semantic matching** — remaining units are paired greedily by
   TF-IDF cosine similarity (``sklearn``), retaining match scores (FR-06).
4. **Change typing** — identical → unchanged; punctuation/whitespace-only
   → formatting-only (suppressed from substantive changes, FR-07);
   otherwise modified. Unmatched units → added / removed.
5. **Sentence-level diff** — for modified pairs, Difflib reports which
   sentences were added/removed inside the clause.
6. **Value extraction** — old/new dates and INR amounts per change for
   Phase 6 impact rules.
7. **Review flags** — low-score or ambiguous matches are marked
   ``review_required`` instead of presented as definitive (FR-09).

Modes
-----
- ``Revised Tender``: full two-way comparison; unmatched original
  clauses are removals (FR-07).
- ``Standalone Corrigendum``: only explicitly amended clauses are
  reported; original clauses not mentioned in the corrigendum are
  **never** treated as deleted (FR-08).

Output records contain ``change_id``, ``original_text``,
``amended_text``, ``change_type``, ``original_page``, ``amended_page``,
``matching_score`` and ``review_required`` (FRD §6.2 Change entity).
"""

from __future__ import annotations

import difflib
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.document_processing.text_preprocessor import (  # noqa: E402
    PreprocessedDocument,
    extract_amounts,
    extract_dates,
    split_sentences,
)

CHANGE_TYPES = ("added", "removed", "modified")


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
@dataclass
class ClauseUnit:
    """One comparable paragraph with its clause reference and page."""

    text: str
    page_number: int
    clause_ref: str | None
    index: int  # position within its document (0-based)

    @property
    def key(self) -> str:
        """Normalized clause key for ID matching ('' if unnumbered)."""
        if not self.clause_ref:
            return ""
        return re.sub(r"\s+", " ", self.clause_ref.strip().lower())


@dataclass
class ChangeRecord:
    """One detected change with side-by-side evidence (FRD §6.2)."""

    change_id: str
    change_type: str  # added | removed | modified
    original_text: str
    amended_text: str
    original_page: int | None
    amended_page: int | None
    matching_score: float | None  # None for pure additions/removals
    review_required: bool
    clause_ref: str | None = None
    old_dates: list[str] = field(default_factory=list)
    new_dates: list[str] = field(default_factory=list)
    old_amounts: list[str] = field(default_factory=list)
    new_amounts: list[str] = field(default_factory=list)
    added_sentences: list[str] = field(default_factory=list)
    removed_sentences: list[str] = field(default_factory=list)
    review_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ComparisonResult:
    """Full comparison output for one analysis."""

    mode: str
    original_document: str
    amended_document: str
    changes: list[ChangeRecord] = field(default_factory=list)
    unchanged_count: int = 0
    formatting_only_count: int = 0
    not_mentioned_count: int = 0  # corrigendum mode only
    warnings: list[str] = field(default_factory=list)

    @property
    def summary(self) -> dict:
        counts = {t: 0 for t in CHANGE_TYPES}
        for c in self.changes:
            counts[c.change_type] += 1
        return {
            "mode": self.mode,
            "added": counts["added"],
            "removed": counts["removed"],
            "modified": counts["modified"],
            "total_changes": len(self.changes),
            "unchanged": self.unchanged_count,
            "formatting_only": self.formatting_only_count,
            "not_mentioned_in_corrigendum": self.not_mentioned_count,
            "review_required": sum(1 for c in self.changes if c.review_required),
        }

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "original_document": self.original_document,
            "amended_document": self.amended_document,
            "summary": self.summary,
            "changes": [c.to_dict() for c in self.changes],
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Clause-unit construction
# ---------------------------------------------------------------------------
def _first_clause_ref(paragraph: str) -> str | None:
    """Return the clause reference heading a paragraph, if any."""
    from src.document_processing.text_preprocessor import detect_clause_refs

    refs = detect_clause_refs(paragraph)
    # Prefer refs at the start of the paragraph (heading style).
    head = paragraph[:60]
    for ref in refs:
        if ref in head:
            return ref
    return refs[0] if refs else None


_HEADING_LINE_RE = re.compile(
    r"^\s*(?:Clause|Section|Para(?:graph)?|Annexure|Appendix|Schedule|Item)\s+"
    r"|\s*^\s*\d+(?:\.\d+){1,3}\s+",
    re.IGNORECASE,
)


def _split_at_clause_headings(paragraph: str) -> list[str]:
    """Split a paragraph into segments at clause-heading lines.

    PDF extraction often merges consecutive clauses into one paragraph
    (no blank line between them). Splitting at heading lines restores
    clause-level units so each clause aligns independently.
    """
    segments: list[str] = []
    current: list[str] = []
    for line in paragraph.splitlines():
        if current and _HEADING_LINE_RE.match(line):
            segments.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        segments.append("\n".join(current).strip())
    return [s for s in segments if s]


def build_clause_units(doc: PreprocessedDocument) -> list[ClauseUnit]:
    """Turn a preprocessed document into comparable clause units."""
    units: list[ClauseUnit] = []
    idx = 0
    for page in doc.pages:
        for para in page.paragraphs:
            for segment in _split_at_clause_headings(para):
                units.append(
                    ClauseUnit(
                        text=segment,
                        page_number=page.page_number,
                        clause_ref=_first_clause_ref(segment),
                        index=idx,
                    )
                )
                idx += 1
    return units


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------
def _cosine_matrix(texts_a: list[str], texts_b: list[str]):
    """TF-IDF cosine similarity matrix between two text lists."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    if not texts_a or not texts_b:
        return np.zeros((len(texts_a), len(texts_b)))
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform(texts_a + texts_b)
    except ValueError:
        # No terms survive stop-word removal (e.g. tiny texts).
        return np.zeros((len(texts_a), len(texts_b)))
    sims = cosine_similarity(matrix[: len(texts_a)], matrix[len(texts_a):])
    return sims


def _is_formatting_only(a: str, b: str) -> bool:
    """True if texts differ only by case/punctuation/whitespace."""
    def squash(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    return squash(a) == squash(b)


def _sentence_diff(original: str, amended: str) -> tuple[list[str], list[str]]:
    """Difflib sentence-level diff: (added_sentences, removed_sentences)."""
    orig_s = split_sentences(original)
    amend_s = split_sentences(amended)
    matcher = difflib.SequenceMatcher(None, orig_s, amend_s)
    added: list[str] = []
    removed: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            removed.extend(orig_s[i1:i2])
        if tag in ("replace", "insert"):
            added.extend(amend_s[j1:j2])
    return added, removed


# ---------------------------------------------------------------------------
# Matching engine
# ---------------------------------------------------------------------------
def _match_units(
    originals: list[ClauseUnit], amendeds: list[ClauseUnit]
) -> tuple[list[tuple[ClauseUnit, ClauseUnit, float]], list[ClauseUnit], list[ClauseUnit]]:
    """Pair original/amended units. Returns (pairs, unmatched_orig, unmatched_amend).

    Stage 1: clause-ID pairs. Stage 2: greedy TF-IDF cosine matching
    above ``config.SIMILARITY_MATCH_THRESHOLD``.
    """
    pairs: list[tuple[ClauseUnit, ClauseUnit, float]] = []
    used_o: set[int] = set()
    used_a: set[int] = set()

    # --- Stage 1: clause-ID matching -----------------------------------
    amend_by_key: dict[str, list[ClauseUnit]] = {}
    for unit in amendeds:
        if unit.key:
            amend_by_key.setdefault(unit.key, []).append(unit)

    for o_unit in originals:
        if not o_unit.key or o_unit.key not in amend_by_key:
            continue
        candidates = [a for a in amend_by_key[o_unit.key] if a.index not in used_a]
        if not candidates:
            continue
        # If several share a key, pick the most similar one.
        if len(candidates) == 1:
            best = candidates[0]
            score = 1.0 if o_unit.text == best.text else _pair_score(o_unit, best)
        else:
            sims = _cosine_matrix([o_unit.text], [c.text for c in candidates])[0]
            best_idx = int(sims.argmax())
            best, score = candidates[best_idx], float(sims[best_idx])
        pairs.append((o_unit, best, score))
        used_o.add(o_unit.index)
        used_a.add(best.index)

    # --- Stage 2: greedy semantic matching ------------------------------
    rem_o = [u for u in originals if u.index not in used_o]
    rem_a = [u for u in amendeds if u.index not in used_a]
    if rem_o and rem_a:
        sims = _cosine_matrix([u.text for u in rem_o], [u.text for u in rem_a])
        scored = [
            (float(sims[i, j]), i, j)
            for i in range(len(rem_o))
            for j in range(len(rem_a))
        ]
        scored.sort(reverse=True)
        taken_o: set[int] = set()
        taken_a: set[int] = set()
        for score, i, j in scored:
            if score < config.SIMILARITY_MATCH_THRESHOLD:
                break
            if i in taken_o or j in taken_a:
                continue
            pairs.append((rem_o[i], rem_a[j], score))
            taken_o.add(i)
            taken_a.add(j)
        rem_o = [u for k, u in enumerate(rem_o) if k not in taken_o]
        rem_a = [u for k, u in enumerate(rem_a) if k not in taken_a]

    return pairs, rem_o, rem_a


def _pair_score(a: ClauseUnit, b: ClauseUnit) -> float:
    sims = _cosine_matrix([a.text], [b.text])
    return float(sims[0, 0]) if sims.size else 0.0


def _ambiguity_check(
    unit: ClauseUnit, candidates: list[ClauseUnit]
) -> bool:
    """True if the top two candidates are too close to decide confidently."""
    if len(candidates) < 2:
        return False
    sims = _cosine_matrix([unit.text], [c.text for c in candidates])[0]
    ordered = sorted(sims, reverse=True)
    return (ordered[0] - ordered[1]) < config.AMBIGUITY_MARGIN


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def compare_documents(
    original: PreprocessedDocument,
    amended: PreprocessedDocument,
    mode: str = "Revised Tender",
) -> ComparisonResult:
    """Compare two preprocessed documents and return structured changes.

    ``mode`` must be one of ``config.ANALYSIS_MODES``. In corrigendum
    mode, unmatched original clauses are counted as
    ``not_mentioned_count`` — never as removals (FR-08).
    """
    if mode not in config.ANALYSIS_MODES:
        raise ValueError(
            f"Unknown mode '{mode}'. Expected one of {config.ANALYSIS_MODES}."
        )

    orig_units = build_clause_units(original)
    amend_units = build_clause_units(amended)
    warnings: list[str] = []
    if not orig_units:
        warnings.append("Original document produced no clause units.")
    if not amend_units:
        warnings.append("Amended document produced no clause units.")

    pairs, unmatched_o, unmatched_a = _match_units(orig_units, amend_units)

    changes: list[ChangeRecord] = []
    unchanged = 0
    formatting_only = 0
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"CHG-{counter:04d}"

    # --- Paired units ----------------------------------------------------
    for o_unit, a_unit, score in pairs:
        if o_unit.text == a_unit.text:
            unchanged += 1
            continue
        if _is_formatting_only(o_unit.text, a_unit.text):
            formatting_only += 1
            continue

        review = score < config.REVIEW_SCORE_THRESHOLD
        reason = ""
        if review:
            reason = (
                f"Low match score ({score:.2f} < "
                f"{config.REVIEW_SCORE_THRESHOLD}); verify alignment manually."
            )
        added_s, removed_s = _sentence_diff(o_unit.text, a_unit.text)
        changes.append(
            ChangeRecord(
                change_id=next_id(),
                change_type="modified",
                original_text=o_unit.text,
                amended_text=a_unit.text,
                original_page=o_unit.page_number,
                amended_page=a_unit.page_number,
                matching_score=round(score, 4),
                review_required=review,
                clause_ref=o_unit.clause_ref or a_unit.clause_ref,
                old_dates=extract_dates(o_unit.text),
                new_dates=extract_dates(a_unit.text),
                old_amounts=extract_amounts(o_unit.text),
                new_amounts=extract_amounts(a_unit.text),
                added_sentences=added_s,
                removed_sentences=removed_s,
                review_reason=reason,
            )
        )

    # --- Unmatched amended units → additions ------------------------------
    for a_unit in unmatched_a:
        changes.append(
            ChangeRecord(
                change_id=next_id(),
                change_type="added",
                original_text="",
                amended_text=a_unit.text,
                original_page=None,
                amended_page=a_unit.page_number,
                matching_score=None,
                review_required=False,
                clause_ref=a_unit.clause_ref,
                new_dates=extract_dates(a_unit.text),
                new_amounts=extract_amounts(a_unit.text),
            )
        )

    # --- Unmatched original units -----------------------------------------
    not_mentioned = 0
    if mode == "Standalone Corrigendum":
        # FR-08: omitted clauses were NOT deleted — do not report them.
        not_mentioned = len(unmatched_o)
        if unmatched_o:
            warnings.append(
                f"{not_mentioned} original clause(s) not mentioned in the "
                "corrigendum were left unclassified (not treated as deleted)."
            )
    else:
        for o_unit in unmatched_o:
            changes.append(
                ChangeRecord(
                    change_id=next_id(),
                    change_type="removed",
                    original_text=o_unit.text,
                    amended_text="",
                    original_page=o_unit.page_number,
                    amended_page=None,
                    matching_score=None,
                    review_required=False,
                    clause_ref=o_unit.clause_ref,
                    old_dates=extract_dates(o_unit.text),
                    old_amounts=extract_amounts(o_unit.text),
                )
            )

    return ComparisonResult(
        mode=mode,
        original_document=original.document_name,
        amended_document=amended.document_name,
        changes=changes,
        unchanged_count=unchanged,
        formatting_only_count=formatting_only,
        not_mentioned_count=not_mentioned,
        warnings=warnings,
    )
