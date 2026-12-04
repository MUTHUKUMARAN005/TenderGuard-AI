"""Text feature construction for amendment classification (Phase 5).

Combines the original and amended clause texts into a single document
with explicit, meaningful separators so the TF-IDF model sees both the
"before" and "after" states:

    ORIGINAL: <original_text> [SEP] AMENDED: <amended_text>

Dates, numbers, negations and monetary values are preserved verbatim —
no lowercasing or stemming is applied here (TF-IDF handles case via
its own token pattern; values like ``15-01-2026`` and ``Rs. 50,000/-``
remain intact as tokens).
"""

from __future__ import annotations

SEPARATOR = "[SEP]"


def combine_text(original_text: str, amended_text: str) -> str:
    """Combine an original/amended clause pair into one feature string."""
    original = (original_text or "").strip()
    amended = (amended_text or "").strip()
    return f"ORIGINAL: {original} {SEPARATOR} AMENDED: {amended}"


def combine_texts(
    original_texts: list[str], amended_texts: list[str]
) -> list[str]:
    """Vectorised form of :func:`combine_text` for whole datasets."""
    if len(original_texts) != len(amended_texts):
        raise ValueError(
            f"Length mismatch: {len(original_texts)} originals vs "
            f"{len(amended_texts)} amended."
        )
    return [
        combine_text(o, a) for o, a in zip(original_texts, amended_texts)
    ]
