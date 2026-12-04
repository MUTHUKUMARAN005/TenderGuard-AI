"""Pure UI helper functions for the Streamlit frontend (Phase 8).

Kept free of Streamlit imports so they can be unit-tested directly.
"""

from __future__ import annotations

import difflib
import html
import re

PRIORITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
PRIORITY_COLORS = {
    "Critical": "#c0392b",
    "High": "#e67e22",
    "Medium": "#f1c40f",
    "Low": "#27ae60",
}


def highlight_diff(original: str, amended: str) -> tuple[str, str]:
    """Word-level diff highlighting as safe HTML.

    Returns ``(original_html, amended_html)`` where changed words are
    wrapped in ``<mark>`` (red tint for removed, green for added).
    All text is HTML-escaped first.
    """
    orig_words = (original or "").split()
    amend_words = (amended or "").split()
    matcher = difflib.SequenceMatcher(None, orig_words, amend_words)

    orig_parts: list[str] = []
    amend_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            orig_parts.append(html.escape(" ".join(orig_words[i1:i2])))
            amend_parts.append(html.escape(" ".join(amend_words[j1:j2])))
        elif tag in ("replace", "delete"):
            orig_parts.append(
                '<mark class="diff-del">'
                + html.escape(" ".join(orig_words[i1:i2]))
                + "</mark>"
            )
        if tag in ("replace", "insert"):
            amend_parts.append(
                '<mark class="diff-add">'
                + html.escape(" ".join(amend_words[j1:j2]))
                + "</mark>"
            )
    return " ".join(orig_parts), " ".join(amend_parts)


def compute_kpis(records: list) -> dict:
    """Aggregate KPI counts from ImpactRecord list."""
    by_priority: dict[str, int] = {p: 0 for p in PRIORITY_ORDER}
    by_category: dict[str, int] = {}
    review = 0
    for r in records:
        by_priority[r.priority] = by_priority.get(r.priority, 0) + 1
        by_category[r.category] = by_category.get(r.category, 0) + 1
        if r.review_required:
            review += 1
    return {
        "total": len(records),
        "critical": by_priority.get("Critical", 0),
        "high": by_priority.get("High", 0),
        "critical_high": by_priority.get("Critical", 0) + by_priority.get("High", 0),
        "review_required": review,
        "by_priority": by_priority,
        "by_category": by_category,
    }


def filter_records(
    records: list,
    categories: list[str] | None = None,
    priorities: list[str] | None = None,
    review_only: bool = False,
) -> list:
    """Filter ImpactRecords by category/priority/review flag."""
    out = records
    if categories:
        out = [r for r in out if r.category in categories]
    if priorities:
        out = [r for r in out if r.priority in priorities]
    if review_only:
        out = [r for r in out if r.review_required]
    return out


def records_to_dataframe(records: list):
    """Convert ImpactRecords to a pandas DataFrame for tables/exports."""
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "Change ID": r.change_id,
                "Category": r.category,
                "Confidence": r.confidence,
                "Priority": r.priority,
                "Rule": r.rule_id,
                "Review": "Yes" if r.review_required else "No",
                "Original (p.)": r.original_page,
                "Amended (p.)": r.amended_page,
                "Rationale": r.rationale,
                "Action": r.action,
                "Original Text": r.original_text,
                "Amended Text": r.amended_text,
            }
            for r in records
        ]
    )


def priority_badge(priority: str) -> str:
    """HTML badge for a priority level."""
    color = PRIORITY_COLORS.get(priority, "#7f8c8d")
    return (
        f'<span style="background:{color};color:#fff;padding:2px 10px;'
        f'border-radius:12px;font-size:0.85em;font-weight:600;">'
        f"{html.escape(priority)}</span>"
    )
