"""Model-compatible explainability for amendment predictions (Phase 9).

Two explanation types, clearly distinguished:

- **Per-prediction (linear models):** for Logistic Regression (and any
  linear classifier exposing ``coef_``), each TF-IDF feature's
  contribution to the predicted class is ``coef × tfidf_value`` for
  that specific input. The top contributing words/phrases are shown.
  This is a faithful, per-instance explanation.

- **Global (non-linear models):** for Random Forest and other models
  without linear coefficients, model-wide feature importances are
  reported and explicitly labelled as *global* — they describe the
  model overall, NOT this specific prediction.

The selected production model (Logistic Regression) uses the
per-prediction method. Explanations always reference the actual
loaded pipeline — never fabricated terms.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.features import combine_text  # noqa: E402


@dataclass
class TermContribution:
    term: str
    contribution: float


@dataclass
class Explanation:
    """Explanation for one prediction."""

    category: str
    confidence: float | None
    explanation_type: str  # "per_prediction" | "global"
    top_terms: list[TermContribution] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        data["top_terms"] = [asdict(t) for t in self.top_terms]
        return data


def _feature_names(pipeline) -> list[str]:
    """Feature names from the TF-IDF union (word + char prefixed)."""
    tfidf = pipeline.named_steps["tfidf"]
    names: list[str] = []
    for name, vectorizer in tfidf.transformer_list:
        feats = vectorizer.get_feature_names_out()
        names.extend(f"{name}:{f}" for f in feats)
    return names


def _unwrap_classifier(pipeline):
    """Return the underlying classifier (unwrapping calibration)."""
    clf = pipeline.named_steps["clf"]
    # CalibratedClassifierCV wraps the base estimator.
    if hasattr(clf, "calibrated_classifiers_"):
        return clf.calibrated_classifiers_[0].base_estimator
    return clf


def explain_prediction(
    original_text: str,
    amended_text: str,
    top_k: int = 8,
    pipeline=None,
) -> Explanation:
    """Explain one prediction with the loaded pipeline.

    Falls back to global importance for non-linear models and labels
    the explanation type accordingly.
    """
    if pipeline is None:
        if not config.BEST_MODEL_PATH.exists():
            raise RuntimeError(
                "No trained model found. Run `python scripts/train_model.py`."
            )
        pipeline = joblib.load(config.BEST_MODEL_PATH)

    text = combine_text(original_text, amended_text)
    category = str(pipeline.predict([text])[0])
    classes = list(pipeline.classes_)
    class_idx = classes.index(category)

    confidence = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([text])[0]
        confidence = round(float(proba[class_idx]), 4)

    clf = _unwrap_classifier(pipeline)
    tfidf = pipeline.named_steps["tfidf"]
    feature_names = _feature_names(pipeline)

    # --- Linear per-prediction explanation ------------------------------
    if hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_)
        # Binary classifiers have coef shape (1, n); multiclass (n_classes, n).
        row = coef[0] if coef.ndim == 2 and coef.shape[0] == 1 else coef[class_idx]
        values = tfidf.transform([text]).toarray()[0]
        contributions = row * values
        order = np.argsort(contributions)[::-1]
        # Prefer human-readable word features over char_wb sub-tokens.
        word_idx = [i for i in order if feature_names[i].startswith("word:")]
        chosen = word_idx if word_idx else list(order)
        top = [
            TermContribution(
                term=feature_names[i].split(":", 1)[1],
                contribution=round(float(contributions[i]), 4),
            )
            for i in chosen[:top_k]
            if contributions[i] > 0
        ]
        return Explanation(
            category=category,
            confidence=confidence,
            explanation_type="per_prediction",
            top_terms=top,
            note=(
                "Per-prediction explanation: TF-IDF feature × linear "
                "coefficient contributions for this input."
            ),
        )

    # --- Global fallback for non-linear models ---------------------------
    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_)
        order = np.argsort(importances)[::-1]
        top = [
            TermContribution(
                term=feature_names[i],
                contribution=round(float(importances[i]), 4),
            )
            for i in order[:top_k]
        ]
        return Explanation(
            category=category,
            confidence=confidence,
            explanation_type="global",
            top_terms=top,
            note=(
                "Global feature importance (model-wide, not specific to "
                "this prediction) — the selected model is non-linear."
            ),
        )

    return Explanation(
        category=category,
        confidence=confidence,
        explanation_type="global",
        top_terms=[],
        note="This model type does not expose feature-level explanations.",
    )


def explain_batch(
    pairs: list[tuple[str, str]], top_k: int = 8, pipeline=None
) -> list[Explanation]:
    """Explain many predictions (loads the pipeline once)."""
    if pipeline is None:
        if not config.BEST_MODEL_PATH.exists():
            raise RuntimeError(
                "No trained model found. Run `python scripts/train_model.py`."
            )
        pipeline = joblib.load(config.BEST_MODEL_PATH)
    return [
        explain_prediction(o, a, top_k=top_k, pipeline=pipeline)
        for o, a in pairs
    ]
