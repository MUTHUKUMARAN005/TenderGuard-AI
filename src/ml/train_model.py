"""Supervised training of the tender amendment classifier (Phase 5).

Trains and compares four TF-IDF pipelines — Logistic Regression,
Multinomial Naive Bayes, Linear SVM (calibrated) and Random Forest —
plus a keyword baseline, using a **grouped split by ``tender_id``** so
no tender appears in more than one split (FR-12).

Protocol
--------
1. Load ``data/processed/tender_amendments.csv`` and validate it.
2. Grouped split: ~20% of tenders → test (untouched until final
   evaluation); of the rest, ~20% → validation (model selection);
   remainder → training.
3. Fit each pipeline on training data only (TF-IDF fitted inside the
   pipeline → no leakage).
4. Select the best model by **validation macro F1**.
5. Evaluate the winner on the untouched test set.
6. Persist the winner (joblib) and all actual metrics (JSON).

⚠️ The bundled dataset is **synthetic demonstration data**. Metrics
reported here describe performance on synthetic data only and must
never be presented as real-world procurement performance. Real-data
evaluation is reported separately once genuine annotated data exists
(FRD §8.2).

Run from the project root::

    python scripts/train_model.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.dataset_schema import validate_dataframe  # noqa: E402
from src.ml.evaluate_model import (  # noqa: E402
    evaluate_pipeline,
    evaluate_predictions,
    keyword_baseline_predict,
)
from src.ml.features import combine_texts  # noqa: E402

MODEL_VERSION = "tgai-clf-v1"


def build_tfidf() -> FeatureUnion:
    """Word + character TF-IDF union (dates/amounts survive as tokens)."""
    word = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=2,
        sublinear_tf=True, lowercase=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2,
        sublinear_tf=True, lowercase=True,
    )
    return FeatureUnion([("word", word), ("char", char)])


def build_candidates() -> dict[str, Pipeline]:
    """The four candidate pipelines (fresh instances per call)."""
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", build_tfidf()),
                ("clf", LogisticRegression(max_iter=1000, C=10)),
            ]
        ),
        "naive_bayes": Pipeline(
            [
                ("tfidf", build_tfidf()),
                ("clf", MultinomialNB(alpha=0.1)),
            ]
        ),
        "linear_svm_calibrated": Pipeline(
            [
                ("tfidf", build_tfidf()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=1.0, max_iter=3000), cv=3
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("tfidf", build_tfidf()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300, random_state=config.RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def grouped_split(df: pd.DataFrame):
    """Grouped train/val/test split by tender_id (no tender leakage)."""
    groups = df["tender_id"].to_numpy()
    # Step 1: hold out test tenders.
    gss_test = GroupShuffleSplit(
        n_splits=1, test_size=config.TEST_FRACTION,
        random_state=config.RANDOM_SEED,
    )
    train_val_idx, test_idx = next(gss_test.split(df, groups=groups))
    rest = df.iloc[train_val_idx]
    # Step 2: hold out validation tenders from the remainder.
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=config.VAL_FRACTION,
        random_state=config.RANDOM_SEED,
    )
    train_idx_rel, val_idx_rel = next(
        gss_val.split(rest, groups=rest["tender_id"].to_numpy())
    )
    train = rest.iloc[train_idx_rel]
    val = rest.iloc[val_idx_rel]
    test = df.iloc[test_idx]
    return train, val, test


def _texts(df: pd.DataFrame) -> list[str]:
    return combine_texts(
        df["original_text"].astype(str).tolist(),
        df["amended_text"].astype(str).tolist(),
    )


def train_and_evaluate(dataset_path: Path | None = None) -> dict:
    """Full training run. Returns the metrics dict (also saved to disk)."""
    dataset_path = dataset_path or config.PROCESSED_DATASET_PATH
    df = pd.read_csv(dataset_path)

    issues = validate_dataframe(df)
    if issues:
        raise ValueError(f"Dataset failed validation: {issues}")

    train, val, test = grouped_split(df)
    # Leakage guard: assert disjoint tender groups.
    assert not (set(train["tender_id"]) & set(test["tender_id"]))
    assert not (set(train["tender_id"]) & set(val["tender_id"]))
    assert not (set(val["tender_id"]) & set(test["tender_id"]))

    X_train, y_train = _texts(train), train["change_category"].tolist()
    X_val, y_val = _texts(val), val["change_category"].tolist()
    X_test, y_test = _texts(test), test["change_category"].tolist()

    labels = list(config.CHANGE_CATEGORIES)
    results: dict = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset_path),
            "total_rows": int(len(df)),
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "test_rows": int(len(test)),
            "train_tenders": int(train["tender_id"].nunique()),
            "val_tenders": int(val["tender_id"].nunique()),
            "test_tenders": int(test["tender_id"].nunique()),
            "data_origin_counts": {
                str(k): int(v)
                for k, v in df["data_origin"].value_counts().items()
            },
            "note": (
                "Synthetic demonstration data — metrics describe "
                "synthetic-data performance only, NOT real-world "
                "procurement performance."
            ),
        },
        "models": {},
        "baseline": {},
        "selected_model": "",
        "test_metrics": {},
    }

    # --- Train candidates, select on validation macro F1 ----------------
    best_name, best_val_f1, best_pipeline = "", -1.0, None
    for name, pipeline in build_candidates().items():
        pipeline.fit(X_train, y_train)
        val_metrics = evaluate_pipeline(pipeline, X_val, y_val)
        results["models"][name] = {"validation": val_metrics}
        print(f"  {name}: val macro F1 = {val_metrics['macro_f1']}")
        if val_metrics["macro_f1"] > best_val_f1:
            best_name, best_val_f1, best_pipeline = (
                name, val_metrics["macro_f1"], pipeline,
            )

    # --- Keyword baseline (untrained reference point) --------------------
    base_val = evaluate_predictions(
        y_val,
        [keyword_baseline_predict(o, a) for o, a in
         zip(val["original_text"], val["amended_text"])],
        labels,
    )
    base_test = evaluate_predictions(
        y_test,
        [keyword_baseline_predict(o, a) for o, a in
         zip(test["original_text"], test["amended_text"])],
        labels,
    )
    results["baseline"] = {"validation": base_val, "test": base_test}
    print(f"  keyword_baseline: val macro F1 = {base_val['macro_f1']}")

    # --- Final evaluation of the winner on untouched test data -----------
    test_metrics = evaluate_pipeline(best_pipeline, X_test, y_test)
    results["models"][best_name]["test"] = test_metrics
    results["selected_model"] = best_name
    results["test_metrics"] = test_metrics
    print(f"Selected: {best_name} | test macro F1 = {test_metrics['macro_f1']}")

    # --- Persist ----------------------------------------------------------
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, config.BEST_MODEL_PATH)
    with open(config.METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved model -> {config.BEST_MODEL_PATH}")
    print(f"Saved metrics -> {config.METRICS_PATH}")
    return results


def main() -> int:
    print("=" * 70)
    print("TenderGuard AI — Phase 5: Model Training & Evaluation")
    print("=" * 70)
    print("⚠️  Training on SYNTHETIC demonstration data.\n")
    train_and_evaluate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
