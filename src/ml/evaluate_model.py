"""Model evaluation utilities (Phase 5).

Computes accuracy, per-class precision/recall/F1, macro F1 and the
confusion matrix for a fitted pipeline on a held-out set. All metrics
are computed from actual predictions — nothing is hardcoded.

Also provides the keyword-based baseline classifier (FR-11) used as a
comparison point: it predicts from hand-written keyword rules without
any training, so the ML models must beat a transparent heuristic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.features import combine_text  # noqa: E402

# Keyword rules for the baseline (transparent, untrained).
KEYWORD_RULES: dict[str, tuple[str, ...]] = {
    "Deadline Change": (
        "last date", "submission of bids", "bid opening", "deadline",
        "extended to", "preponed", "postponed", "rescheduled",
        "pre-bid meeting", "site visit",
    ),
    "Document Requirement Change": (
        "certificate", "document", "affidavit", "declaration",
        "mandatory", "optional", "submit a copy", "upload",
        "annexure", "format",
    ),
    "Eligibility Change": (
        "experience", "turnover", "net worth", "eligible",
        "qualification", "similar work", "similar works",
        "registered", "oem", "authorised dealer",
    ),
    "Financial Change": (
        "emd", "earnest money", "tender fee", "performance security",
        "payment", "liquidated damages", "security deposit",
        "bank guarantee", "estimated cost", "price quoted",
    ),
    "Technical Specification Change": (
        "capacity", "conform to", "warranty", "make or equivalent",
        "dimensions", "volts", "efficiency", "flow rate",
        "noise level", "phases", "is ", "standard",
    ),
    "Contract Condition Change": (
        "contract period", "delivery period", "defect liability",
        "termination", "penalty", "insurance cover", "sublet",
        "contract value", "agreement", "extendable",
    ),
}


def keyword_baseline_predict(original_text: str, amended_text: str) -> str:
    """Predict a category from keyword hits in the amended text.

    Falls back to ``Other Change`` when no rule fires. Deterministic
    and fully explainable — the reference point ML models must beat.
    """
    text = combine_text(original_text, amended_text).lower()
    best_category, best_hits = "Other Change", 0
    for category, keywords in KEYWORD_RULES.items():
        hits = sum(1 for kw in keywords if kw in text)
        if hits > best_hits:
            best_category, best_hits = category, hits
    return best_category


def evaluate_predictions(
    y_true: list[str], y_pred: list[str], labels: list[str]
) -> dict:
    """Compute the full metric bundle for one evaluation set."""
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = {
        label: {
            "precision": round(float(report[label]["precision"]), 4),
            "recall": round(float(report[label]["recall"]), 4),
            "f1": round(float(report[label]["f1-score"]), 4),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "labels": list(labels),
    }


def evaluate_pipeline(pipeline, texts: list[str], y_true: list[str]) -> dict:
    """Run a fitted pipeline and return its metric bundle."""
    y_pred = pipeline.predict(texts)
    return evaluate_predictions(y_true, list(y_pred), list(config.CHANGE_CATEGORIES))
