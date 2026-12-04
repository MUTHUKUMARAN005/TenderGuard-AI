"""Phase 5 tests — ML training, evaluation and inference.

Training runs once per session (module-scoped fixture) on the
synthetic dataset. Tests assert structural properties (grouped split,
real computed metrics, artifact files) — never hardcoded accuracies.

Run:  pytest tests/ -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


@pytest.fixture(scope="module")
def trained():
    from src.ml.train_model import train_and_evaluate
    return train_and_evaluate()


def test_grouped_split_has_no_leakage():
    from src.ml.train_model import grouped_split
    df = pd.read_csv(config.PROCESSED_DATASET_PATH)
    train, val, test = grouped_split(df)
    assert not (set(train["tender_id"]) & set(test["tender_id"]))
    assert not (set(train["tender_id"]) & set(val["tender_id"]))
    assert not (set(val["tender_id"]) & set(test["tender_id"]))
    assert len(train) + len(val) + len(test) == len(df)


def test_metrics_are_real_and_complete(trained):
    assert trained["selected_model"] in (
        "logistic_regression", "naive_bayes",
        "linear_svm_calibrated", "random_forest",
    )
    tm = trained["test_metrics"]
    assert 0.0 <= tm["macro_f1"] <= 1.0
    assert set(tm["per_class"]) == set(config.CHANGE_CATEGORIES)
    assert len(tm["confusion_matrix"]) == 7
    assert "validation" in trained["baseline"]
    # Synthetic provenance must be recorded.
    assert trained["dataset"]["data_origin_counts"] == {"synthetic": 700}


def test_artifacts_saved(trained):
    assert config.BEST_MODEL_PATH.exists()
    assert config.METRICS_PATH.exists()
    with open(config.METRICS_PATH, encoding="utf-8") as fh:
        saved = json.load(fh)
    assert saved["model_version"] == trained["model_version"]


def test_predict_single_returns_valid_category(trained):
    from src.ml.predict import predict_single
    pred = predict_single(
        "The last date for submission of bids is 15-01-2026 up to 15:00 hours.",
        "The last date for submission of bids is extended to 30-01-2026 up to 15:00 hours.",
    )
    assert pred.category in config.CHANGE_CATEGORIES
    assert pred.confidence is None or 0.0 <= pred.confidence <= 1.0
    assert isinstance(pred.review_required, bool)


def test_predict_batch(trained):
    from src.ml.predict import predict_batch
    preds = predict_batch(
        [
            ("The EMD is Rs. 50,000/-.", "The EMD is revised to Rs. 1,00,000/-."),
            ("The bidder should have 3 years of experience.",
             "The bidder should have 5 years of experience."),
        ]
    )
    assert len(preds) == 2
    assert all(p.category in config.CHANGE_CATEGORIES for p in preds)
    assert predict_batch([]) == []


def test_keyword_baseline_runs():
    from src.ml.evaluate_model import keyword_baseline_predict
    label = keyword_baseline_predict(
        "The EMD is Rs. 50,000/-.",
        "The EMD is revised to Rs. 1,00,000/-.",
    )
    assert label in config.CHANGE_CATEGORIES
