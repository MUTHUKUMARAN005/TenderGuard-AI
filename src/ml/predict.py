"""Inference for the tender amendment classifier (Phase 5).

Provides:
- :func:`predict_single` — classify one original/amended clause pair.
- :func:`predict_batch` — classify many pairs (e.g. all ChangeRecords
  from Phase 4).

Confidence is returned **only** when the loaded pipeline supports
``predict_proba`` (Logistic Regression, Naive Bayes, calibrated SVM,
Random Forest all do). Predictions below
``config.LOW_CONFIDENCE_THRESHOLD`` are flagged ``review_required``
for manual verification (FR-13). A missing model raises
:class:`ModelNotTrainedError` — callers should fall back to
comparison-only output (FRD alternative flow).
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.features import combine_text  # noqa: E402


class ModelNotTrainedError(RuntimeError):
    """Raised when inference is requested but no model artifact exists."""


@dataclass
class Prediction:
    """One classification result with evidence and review flag."""

    category: str
    confidence: float | None  # None when the model cannot provide it
    review_required: bool
    model_version: str
    original_text: str
    amended_text: str

    def to_dict(self) -> dict:
        return asdict(self)


_pipeline = None
_model_version = "unknown"


def _load_pipeline():
    global _pipeline, _model_version
    if _pipeline is not None:
        return _pipeline
    if not config.BEST_MODEL_PATH.exists():
        raise ModelNotTrainedError(
            f"No trained model found at {config.BEST_MODEL_PATH}. "
            "Run `python scripts/train_model.py` first."
        )
    _pipeline = joblib.load(config.BEST_MODEL_PATH)
    # Recover the version recorded at training time, if available.
    if config.METRICS_PATH.exists():
        try:
            with open(config.METRICS_PATH, encoding="utf-8") as fh:
                _model_version = json.load(fh).get("model_version", "unknown")
        except (json.JSONDecodeError, OSError):
            _model_version = "unknown"
    return _pipeline


def model_available() -> bool:
    """True if a trained model artifact exists on disk."""
    return config.BEST_MODEL_PATH.exists()


def predict_single(original_text: str, amended_text: str) -> Prediction:
    """Classify one clause pair. Raises ModelNotTrainedError if no model."""
    pipeline = _load_pipeline()
    text = combine_text(original_text, amended_text)
    category = str(pipeline.predict([text])[0])

    confidence: float | None = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([text])[0]
        classes = list(pipeline.classes_)
        confidence = round(float(proba[classes.index(category)]), 4)

    review = confidence is not None and confidence < config.LOW_CONFIDENCE_THRESHOLD
    return Prediction(
        category=category,
        confidence=confidence,
        review_required=review,
        model_version=_model_version,
        original_text=original_text,
        amended_text=amended_text,
    )


def predict_batch(
    pairs: list[tuple[str, str]],
) -> list[Prediction]:
    """Classify many clause pairs. Empty input returns an empty list."""
    if not pairs:
        return []
    pipeline = _load_pipeline()
    texts = [combine_text(o, a) for o, a in pairs]
    categories = pipeline.predict(texts)

    probas = None
    if hasattr(pipeline, "predict_proba"):
        probas = pipeline.predict_proba(texts)
        classes = list(pipeline.classes_)

    results: list[Prediction] = []
    for (original, amended), category, proba in zip(
        pairs, categories, probas if probas is not None else [None] * len(pairs)
    ):
        category = str(category)
        confidence = (
            round(float(proba[classes.index(category)]), 4)
            if proba is not None
            else None
        )
        review = (
            confidence is not None
            and confidence < config.LOW_CONFIDENCE_THRESHOLD
        )
        results.append(
            Prediction(
                category=category,
                confidence=confidence,
                review_required=review,
                model_version=_model_version,
                original_text=original,
                amended_text=amended,
            )
        )
    return results
