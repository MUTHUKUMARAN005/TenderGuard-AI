"""Held-out evaluation for Phase 10 integration testing.

Two concerns are measured **separately**, as the task requires:

1. **Change detection** (Phase 4) — whether the comparison engine
   correctly recovers clause-level modifications/additions/removals when
   given two full documents built from known clause pairs.
2. **ML classification** (Phase 5) — accuracy / macro-F1 / per-class
   metrics of the saved model on a grouped held-out split, plus the
   two business-relevant measures:

   - **Important-change recall** — of all changes that are *important*
     (true category is not "Other Change"), how many were correctly
     recognised as important (predicted category not "Other Change").
   - **False alerts per tender** — for each tender, how many "Other
     Change" ground-truth rows were (wrongly) predicted as an important
     category. Lower is better; this catches over-flagging.

All metrics are computed from real predictions on real (synthetic)
held-out data — nothing is hardcoded. The dataset is clearly synthetic;
metrics are reported with that provenance.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.features import combine_texts  # noqa: E402
from src.ml.evaluate_model import evaluate_predictions  # noqa: E402
from src.ml.train_model import grouped_split  # noqa: E402


IMPORTANT_CATEGORIES = tuple(
    c for c in config.CHANGE_CATEGORIES if c != "Other Change"
)


# ---------------------------------------------------------------------------
# ML classification on held-out data
# ---------------------------------------------------------------------------
def evaluate_classification(
    dataset_path: Path | None = None,
    model_path: Path | None = None,
) -> dict:
    """Evaluate the saved model on the untouched grouped test split."""
    dataset_path = dataset_path or config.PROCESSED_DATASET_PATH
    model_path = model_path or config.BEST_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model at {model_path}")

    df = pd.read_csv(dataset_path)
    _, _, test = grouped_split(df)
    X_test = combine_texts(
        test["original_text"].astype(str).tolist(),
        test["amended_text"].astype(str).tolist(),
    )
    y_true = test["change_category"].tolist()
    pipeline = joblib.load(model_path)
    y_pred = [str(c) for c in pipeline.predict(X_test)]

    labels = list(config.CHANGE_CATEGORIES)
    metrics = evaluate_predictions(y_true, y_pred, labels)
    metrics["important_change_recall"] = important_change_recall(y_true, y_pred)
    metrics["false_alerts_per_tender"] = false_alerts_per_tender(
        test["tender_id"].tolist(), y_true, y_pred
    )
    metrics["n_test"] = int(len(test))
    metrics["test_tenders"] = int(test["tender_id"].nunique())
    metrics["data_origin"] = "synthetic_demonstration"
    return metrics


def important_change_recall(y_true: list[str], y_pred: list[str]) -> float:
    """Recall of detecting important changes (true important -> pred important)."""
    important_true = [
        t for t, p in zip(y_true, y_pred)
        if t in IMPORTANT_CATEGORIES
    ]
    if not important_true:
        return 1.0
    detected = sum(
        1 for t, p in zip(y_true, y_pred)
        if t in IMPORTANT_CATEGORIES and p in IMPORTANT_CATEGORIES
    )
    return round(detected / len(important_true), 4)


def false_alerts_per_tender(
    tender_ids: list[str], y_true: list[str], y_pred: list[str]
) -> dict[str, int]:
    """Count predicted-important rows whose truth was 'Other Change', per tender."""
    per_tender: dict[str, int] = defaultdict(int)
    for tid, t, p in zip(tender_ids, y_true, y_pred):
        if t == "Other Change" and p in IMPORTANT_CATEGORIES:
            per_tender[str(tid)] += 1
    return dict(per_tender)


# ---------------------------------------------------------------------------
# Change detection (Phase 4) evaluated separately from classification
# ---------------------------------------------------------------------------
def build_document(clauses: list[str], name: str = "doc") -> object:
    """Assemble a PreprocessedDocument from a list of clause texts."""
    from src.document_processing.text_preprocessor import (
        PreprocessedDocument,
        PreprocessedPage,
        preprocess_page,
    )
    pages = [preprocess_page(1, "\n\n".join(clauses))]
    return PreprocessedDocument(document_name=name, pages=pages)


def evaluate_change_detection(
    pairs: list[dict],
    mode: str = "Revised Tender",
) -> dict:
    """Recover known clause edits between two constructed documents.

    ``pairs`` is a list of dicts with keys:
        original_text, amended_text, expected_type
    where ``expected_type`` in {modified, added, removed}.

    Returns counts of recovered vs expected changes, measured with the
    comparison engine only (no ML), so detection is isolated from
    classification.
    """
    from src.comparison.document_comparator import compare_documents

    originals = [p["original_text"] for p in pairs if p["expected_type"] != "added"]
    amendeds = [p["amended_text"] for p in pairs if p["expected_type"] != "removed"]

    original_doc = build_document(originals, "original")
    amended_doc = build_document(amendeds, "amended")
    result = compare_documents(original_doc, amended_doc, mode=mode)

    detected_types = {c.change_type for c in result.changes}
    expected_types = {p["expected_type"] for p in pairs}

    recovered = len(result.changes)
    expected = sum(1 for p in pairs if p["expected_type"] != "unchanged")
    # 'unchanged' pairs should produce no change record.
    unchanged_pairs = [p for p in pairs if p.get("expected_type") == "unchanged"]
    spurious = max(0, recovered - expected)

    return {
        "detected_changes": recovered,
        "expected_substantive_changes": expected,
        "detected_types": sorted(detected_types),
        "expected_types": sorted(expected_types),
        "spurious_changes": spurious,
        "unchanged_pairs": len(unchanged_pairs),
        "summary": result.summary,
    }
