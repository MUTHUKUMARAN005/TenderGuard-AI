"""Recommended actions and supplier-profile checks (Phase 6).

Generates category-specific, actionable recommendations for every
amendment (FR-16) and — when the bidder supplies an optional profile —
personalised warnings comparing their experience, turnover and
certificates against the amended requirements (FR-17).

⚠️ Warnings are decision support only. They never claim guaranteed
eligibility or legal compliance; every message directs the bidder to
verify against the official tender documents.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.impact.impact_analyzer import (  # noqa: E402
    assess_impact,
    parse_first_amount,
    parse_number_near,
)

# Category-specific base actions (priority wording is added by urgency).
ACTIONS: dict[str, str] = {
    "Deadline Change": (
        "Update your bid calendar with the revised date and re-plan "
        "document preparation and submission accordingly."
    ),
    "Document Requirement Change": (
        "Add the newly required document(s) to your submission checklist "
        "and arrange them well before the deadline."
    ),
    "Eligibility Change": (
        "Re-check your eligibility against the revised criteria and "
        "prepare supporting evidence (work orders, audited statements)."
    ),
    "Financial Change": (
        "Revise your cost estimate and cash-flow plan for the changed "
        "amounts; arrange the EMD/security before the deadline."
    ),
    "Technical Specification Change": (
        "Verify your offered equipment against the revised specification "
        "and update your technical bid / datasheets if needed."
    ),
    "Contract Condition Change": (
        "Review the revised contract clause with your team/legal advisor "
        "and confirm you can meet the new terms."
    ),
    "Other Change": (
        "Read the revised clause in full and note any administrative "
        "action it implies (address, format, procedure)."
    ),
}

URGENCY: dict[str, str] = {
    "Critical": "ACT IMMEDIATELY — this change can cause bid rejection if missed.",
    "High": "Act promptly — this change materially affects your bid.",
    "Medium": "Review soon — this change may affect your bid preparation.",
    "Low": "For awareness — low direct impact, but confirm nothing is missed.",
}


@dataclass
class SupplierProfile:
    """Optional bidder profile for personalised impact warnings."""

    experience_years: float | None = None
    annual_turnover: float | None = None
    certificates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ImpactRecord:
    """Complete per-change output: ML + impact + recommendation."""

    change_id: str
    category: str
    confidence: float | None
    priority: str
    rationale: str
    rule_id: str
    action: str
    urgency: str
    review_required: bool
    original_text: str
    amended_text: str
    original_page: int | None
    amended_page: int | None
    supplier_warning: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _profile_warning(
    category: str, amended_text: str, profile: SupplierProfile | None
) -> str:
    """Compare the amended requirement against the supplier profile.

    Returns "" when no profile is supplied or no check applies.
    Missing profile values yield "unknown" — never a pass/fail claim.
    """
    if profile is None:
        return ""

    if category == "Eligibility Change":
        required_exp = parse_number_near(amended_text, r"years?")
        required_turn = parse_first_amount(amended_text)
        notes: list[str] = []
        if required_exp is not None:
            if profile.experience_years is None:
                notes.append(
                    f"Amended requirement mentions {required_exp:.0f} years "
                    "of experience, but your profile does not state "
                    "experience — status unknown."
                )
            elif profile.experience_years >= required_exp:
                notes.append(
                    f"Your profile experience ({profile.experience_years:.0f} "
                    f"years) appears to meet the amended requirement "
                    f"({required_exp:.0f} years). Verify against the "
                    "official document."
                )
            else:
                notes.append(
                    f"⚠️ Your profile experience ({profile.experience_years:.0f} "
                    f"years) appears BELOW the amended requirement "
                    f"({required_exp:.0f} years). Review eligibility carefully."
                )
        if required_turn is not None:
            if profile.annual_turnover is None:
                notes.append(
                    "Amended requirement mentions a turnover threshold, but "
                    "your profile does not state turnover — status unknown."
                )
            elif profile.annual_turnover >= required_turn:
                notes.append(
                    "Your profile turnover appears to meet the amended "
                    "threshold. Verify against the official document."
                )
            else:
                notes.append(
                    "⚠️ Your profile turnover appears BELOW the amended "
                    "threshold. Review eligibility carefully."
                )
        return " ".join(notes)

    if category == "Document Requirement Change":
        if not profile.certificates:
            return (
                "Your profile lists no certificates; check whether the "
                "amended document requirement applies to you."
            )
        certs = ", ".join(profile.certificates)
        return (
            f"Your profile lists: {certs}. Confirm each amended "
            "requirement is covered by these or arrange the missing items."
        )

    return ""


def analyze_change(
    change_id: str,
    category: str,
    confidence: float | None,
    original_text: str,
    amended_text: str,
    original_page: int | None = None,
    amended_page: int | None = None,
    profile: SupplierProfile | None = None,
    ml_review_required: bool = False,
) -> ImpactRecord:
    """Combine ML classification + impact rules + recommendation."""
    assessment = assess_impact(category, original_text, amended_text)
    action = ACTIONS.get(category, ACTIONS["Other Change"])
    urgency = URGENCY.get(assessment.priority, URGENCY["Low"])
    warning = _profile_warning(category, amended_text, profile)

    review = bool(
        ml_review_required or assessment.review_required or warning.startswith("⚠️")
    )
    return ImpactRecord(
        change_id=change_id,
        category=category,
        confidence=confidence,
        priority=assessment.priority,
        rationale=assessment.rationale,
        rule_id=assessment.rule_id,
        action=action,
        urgency=urgency,
        review_required=review,
        original_text=original_text,
        amended_text=amended_text,
        original_page=original_page,
        amended_page=amended_page,
        supplier_warning=warning,
    )


def analyze_changes(
    changes: list,
    profile: SupplierProfile | None = None,
    use_ml: bool = True,
) -> list[ImpactRecord]:
    """End-to-end: classify Phase 4 ChangeRecords with ML, then assess.

    ``changes`` are ``ChangeRecord`` objects from the comparison engine.
    When ``use_ml`` is False (or no model is trained), category is taken
    from the record's ``category`` attribute if present, else
    ``Other Change`` — impact rules still run.
    """
    from src.ml.predict import ModelNotTrainedError, predict_batch

    categories: list[str] = []
    confidences: list[float | None] = []
    ml_reviews: list[bool] = []

    if use_ml:
        try:
            preds = predict_batch(
                [(c.original_text, c.amended_text) for c in changes]
            )
            categories = [p.category for p in preds]
            confidences = [p.confidence for p in preds]
            ml_reviews = [p.review_required for p in preds]
        except ModelNotTrainedError:
            categories = [getattr(c, "category", "Other Change") for c in changes]
            confidences = [None] * len(changes)
            ml_reviews = [True] * len(changes)
    else:
        categories = [getattr(c, "category", "Other Change") for c in changes]
        confidences = [None] * len(changes)
        ml_reviews = [False] * len(changes)

    records: list[ImpactRecord] = []
    for change, category, confidence, ml_review in zip(
        changes, categories, confidences, ml_reviews
    ):
        records.append(
            analyze_change(
                change_id=change.change_id,
                category=category,
                confidence=confidence,
                original_text=change.original_text,
                amended_text=change.amended_text,
                original_page=change.original_page,
                amended_page=change.amended_page,
                profile=profile,
                ml_review_required=ml_review,
            )
        )
    return records
