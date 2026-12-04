"""Transparent rule-based business impact assessment (Phase 6).

For every detected amendment, this module determines a business
priority — Critical / High / Medium / Low — from the *direction and
magnitude* of the change, using values actually extracted from the
clause text (dates, INR amounts, years, days, percentages).

Rules are deliberately transparent: every priority is accompanied by a
human-readable rationale citing the compared values and a rule ID, so
a bidder can audit exactly why a change was prioritised (FR-15).

ML classification confidence is kept strictly separate from business
priority — a confident prediction can still be Low priority, and a
low-confidence prediction is flagged for review regardless of priority.
"""

from __future__ import annotations

import re
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

# ---------------------------------------------------------------------------
# Value extraction helpers (operate on clause text)
# ---------------------------------------------------------------------------
_DATE_FORMATS = (
    "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%m-%y",
    "%d %B %Y", "%d %b %Y", "%d-%b-%Y", "%d-%B-%Y",
    "%B %d, %Y", "%b %d, %Y",
)
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"[a-z]*\s+\d{4}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+"
    r"\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(
    r"(?:Rs\.?|₹|INR)\s*([\d,]+(?:\.\d+)?)\s*(/-|lakh|crore)?",
    re.IGNORECASE,
)


def parse_first_date(text: str) -> date | None:
    """Parse the first date found in text, or None if unparseable."""
    match = _DATE_RE.search(text or "")
    if not match:
        return None
    raw = match.group(0).strip()
    for fmt in _DATE_FORMATS:
        try:
            return date.fromisoformat(
                __import__("datetime").datetime.strptime(raw, fmt).date().isoformat()
            )
        except ValueError:
            continue
    return None


def parse_first_amount(text: str) -> float | None:
    """Parse the first INR amount in text as a float (rupees)."""
    match = _AMOUNT_RE.search(text or "")
    if not match:
        return None
    value = float(match.group(1).replace(",", ""))
    suffix = (match.group(2) or "").lower()
    if suffix == "lakh":
        value *= 100_000
    elif suffix == "crore":
        value *= 10_000_000
    return value


def parse_number_near(text: str, unit: str) -> float | None:
    """Parse the first ``<number> <unit>`` occurrence (e.g. years, days)."""
    match = re.search(rf"(\d+(?:\.\d+)?)\s*{unit}\b", text or "", re.IGNORECASE)
    return float(match.group(1)) if match else None


def parse_percent(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", text or "")
    return float(match.group(1)) if match else None


def format_inr(value: float) -> str:
    """Format a rupee amount Indian-style, e.g. Rs. 2,50,000/-."""
    s = str(int(round(value)))
    if len(s) <= 3:
        grouped = s
    else:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        grouped = ",".join(parts + [tail])
    return f"Rs. {grouped}/-"


# ---------------------------------------------------------------------------
# Rule engine
# ---------------------------------------------------------------------------
@dataclass
class ImpactAssessment:
    """Result of applying the impact rules to one change."""

    priority: str  # Critical | High | Medium | Low
    rationale: str  # human-readable, cites compared values
    rule_id: str
    review_required: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _deadline_impact(old: str, new: str) -> ImpactAssessment:
    old_d, new_d = parse_first_date(old), parse_first_date(new)
    if old_d and new_d:
        delta = (new_d - old_d).days
        if delta < 0:
            return ImpactAssessment(
                "Critical",
                f"Deadline shortened from {old_d.isoformat()} to "
                f"{new_d.isoformat()} ({abs(delta)} day(s) earlier). "
                "Immediate action required.",
                "DL-SHORTEN",
            )
        if delta > 0:
            return ImpactAssessment(
                "Medium",
                f"Deadline extended from {old_d.isoformat()} to "
                f"{new_d.isoformat()} ({delta} extra day(s)). "
                "Use the time to prepare, but confirm the new date.",
                "DL-EXTEND",
            )
        return ImpactAssessment(
            "Low", "Deadline date unchanged.", "DL-SAME",
        )
    return ImpactAssessment(
        "High",
        "Deadline wording changed but dates could not be parsed "
        "reliably; verify the new deadline against the official document.",
        "DL-UNPARSEABLE",
        review_required=True,
    )


def _eligibility_impact(old: str, new: str) -> ImpactAssessment:
    old_exp = parse_number_near(old, r"years?")
    new_exp = parse_number_near(new, r"years?")
    old_turn = parse_first_amount(old)
    new_turn = parse_first_amount(new)
    if old_exp is not None and new_exp is not None and new_exp != old_exp:
        if new_exp > old_exp:
            return ImpactAssessment(
                "High",
                f"Experience requirement increased from {old_exp:.0f} to "
                f"{new_exp:.0f} years. Check your eligibility carefully.",
                "EL-EXP-UP",
            )
        return ImpactAssessment(
            "Low",
            f"Experience requirement reduced from {old_exp:.0f} to "
            f"{new_exp:.0f} years.",
            "EL-EXP-DOWN",
        )
    if old_turn and new_turn and new_turn != old_turn:
        if new_turn > old_turn:
            return ImpactAssessment(
                "High",
                f"Turnover requirement increased from {format_inr(old_turn)} "
                f"to {format_inr(new_turn)}.",
                "EL-TURN-UP",
            )
        return ImpactAssessment(
            "Low",
            f"Turnover requirement reduced from {format_inr(old_turn)} "
            f"to {format_inr(new_turn)}.",
            "EL-TURN-DOWN",
        )
    return ImpactAssessment(
        "Medium",
        "Eligibility wording changed; compare old and new criteria "
        "against your profile.",
        "EL-GENERIC",
        review_required=True,
    )


def _document_impact(old: str, new: str) -> ImpactAssessment:
    new_lower = new.lower()
    old_lower = old.lower()
    mandatory_new = "mandatory" in new_lower and "optional" in old_lower
    cert_added = "certificate" in new_lower and "certificate" not in old_lower
    if mandatory_new or cert_added:
        return ImpactAssessment(
            "High",
            "A new document/certificate requirement appears to have been "
            "added or made mandatory. Arrange it before the deadline.",
            "DOC-NEW-REQ",
        )
    if "optional" in new_lower and "mandatory" in old_lower:
        return ImpactAssessment(
            "Low", "A document requirement appears relaxed to optional.",
            "DOC-RELAXED",
        )
    return ImpactAssessment(
        "Medium",
        "Document requirement wording changed; verify the exact "
        "submission list.",
        "DOC-GENERIC",
        review_required=True,
    )


def _financial_impact(old: str, new: str) -> ImpactAssessment:
    old_amt, new_amt = parse_first_amount(old), parse_first_amount(new)
    if old_amt and new_amt and new_amt != old_amt:
        if new_amt > old_amt:
            return ImpactAssessment(
                "High",
                f"Financial amount increased from {format_inr(old_amt)} "
                f"to {format_inr(new_amt)} "
                f"(+{format_inr(new_amt - old_amt)}). Budget accordingly.",
                "FIN-UP",
            )
        return ImpactAssessment(
            "Low",
            f"Financial amount reduced from {format_inr(old_amt)} "
            f"to {format_inr(new_amt)}.",
            "FIN-DOWN",
        )
    old_days = parse_number_near(old, r"days?")
    new_days = parse_number_near(new, r"days?")
    if old_days is not None and new_days is not None and new_days != old_days:
        if new_days > old_days:
            return ImpactAssessment(
                "Medium",
                f"Payment/processing period lengthened from {old_days:.0f} "
                f"to {new_days:.0f} days; cash-flow impact possible.",
                "FIN-DAYS-UP",
            )
        return ImpactAssessment(
            "Low",
            f"Payment/processing period shortened from {old_days:.0f} "
            f"to {new_days:.0f} days.",
            "FIN-DAYS-DOWN",
        )
    return ImpactAssessment(
        "Medium",
        "Financial terms changed; compare old and new amounts carefully.",
        "FIN-GENERIC",
        review_required=True,
    )


def _technical_impact(old: str, new: str) -> ImpactAssessment:
    old_pct = parse_percent(old)
    new_pct = parse_percent(new)
    if old_pct is not None and new_pct is not None and new_pct < old_pct:
        return ImpactAssessment(
            "High",
            f"Technical threshold reduced from {old_pct:.0f}% to "
            f"{new_pct:.0f}%; verify your equipment still qualifies.",
            "TECH-DOWN",
        )
    return ImpactAssessment(
        "Medium",
        "Technical specification changed; verify your offered equipment "
        "against the revised specification.",
        "TECH-GENERIC",
        review_required=True,
    )


def _contract_impact(old: str, new: str) -> ImpactAssessment:
    old_m = parse_number_near(old, r"months?")
    new_m = parse_number_near(new, r"months?")
    if old_m is not None and new_m is not None and new_m != old_m:
        if new_m < old_m:
            return ImpactAssessment(
                "High",
                f"Contract/delivery period shortened from {old_m:.0f} to "
                f"{new_m:.0f} months; check delivery feasibility.",
                "CON-DUR-DOWN",
            )
        return ImpactAssessment(
            "Medium",
            f"Contract/delivery period extended from {old_m:.0f} to "
            f"{new_m:.0f} months.",
            "CON-DUR-UP",
        )
    old_pct, new_pct = parse_percent(old), parse_percent(new)
    if old_pct is not None and new_pct is not None and new_pct > old_pct:
        return ImpactAssessment(
            "High",
            f"Penalty/rate increased from {old_pct:.0f}% to {new_pct:.0f}%; "
            "review your risk exposure.",
            "CON-PEN-UP",
        )
    return ImpactAssessment(
        "Medium",
        "Contract condition changed; review the revised clause in full.",
        "CON-GENERIC",
        review_required=True,
    )


def _other_impact(old: str, new: str) -> ImpactAssessment:
    return ImpactAssessment(
        "Low",
        "Administrative/other change with no clear financial or "
        "eligibility impact; skim to confirm nothing is missed.",
        "OTH-GENERIC",
        review_required=True,
    )


_RULES = {
    "Deadline Change": _deadline_impact,
    "Eligibility Change": _eligibility_impact,
    "Document Requirement Change": _document_impact,
    "Financial Change": _financial_impact,
    "Technical Specification Change": _technical_impact,
    "Contract Condition Change": _contract_impact,
    "Other Change": _other_impact,
}


def assess_impact(
    category: str, original_text: str, amended_text: str
) -> ImpactAssessment:
    """Apply the category rule to one change. Unknown categories fall
    back to the Other rule with a review flag."""
    rule = _RULES.get(category, _other_impact)
    return rule(original_text, amended_text)
