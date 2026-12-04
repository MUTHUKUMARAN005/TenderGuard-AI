"""Phase 2 tests — synthetic dataset, preprocessing and validation.

Run:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.dataset_schema import validate_dataframe  # noqa: E402
from src.ml.preprocessing import clean_dataframe, normalize_text  # noqa: E402
from src.ml.synthetic_generator import generate_synthetic_dataset  # noqa: E402


def test_synthetic_dataset_size_and_balance():
    df = generate_synthetic_dataset()
    assert len(df) == 700
    counts = df["change_category"].value_counts()
    for category in config.CHANGE_CATEGORIES:
        assert counts[category] == 100, f"{category}: {counts[category]}"


def test_synthetic_rows_are_labelled_honestly():
    df = generate_synthetic_dataset()
    assert set(df["data_origin"].unique()) == {"synthetic"}
    assert set(df["annotation_status"].unique()) == {"synthetic_unverified"}
    assert not df["source_url"].astype(str).str.startswith("http").any()


def test_synthetic_dataset_is_deterministic():
    a = generate_synthetic_dataset(seed=42)
    b = generate_synthetic_dataset(seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_dataset_preserves_tender_groups():
    df = generate_synthetic_dataset()
    assert df["tender_id"].nunique() == 70
    assert df["amendment_id"].is_unique


def test_generated_dataset_validates_clean():
    df = generate_synthetic_dataset()
    cleaned, _ = clean_dataframe(df)
    assert validate_dataframe(cleaned) == []


def test_normalize_preserves_values():
    text = "EMD is Rs. 2,50,000/- and bids are NOT accepted after 30-01-2026."
    out = normalize_text(text)
    assert "2,50,000" in out
    assert "30-01-2026" in out
    assert "NOT" in out
    # Whitespace collapsed, curly quotes canonicalised.
    assert normalize_text("  hello\u2019s   world  ") == "hello's world"


def test_clean_drops_duplicates_and_invalid_labels():
    df = generate_synthetic_dataset()
    bad = df.iloc[[0]].copy()
    bad["change_category"] = "Not A Category"
    dup = df.iloc[[1]].copy()
    combined = pd.concat([df, bad, dup], ignore_index=True)
    cleaned, report = clean_dataframe(combined)
    assert report["dropped_invalid_category"] == 1
    assert report["dropped_exact_duplicates"] == 1
    assert len(cleaned) == 700
    assert validate_dataframe(cleaned) == []


def test_validator_catches_bad_data():
    df = generate_synthetic_dataset()
    df.loc[0, "change_category"] = "Bogus"
    df.loc[1, "data_origin"] = "real"  # real row without http URL
    issues = validate_dataframe(df)
    assert any("Invalid change_category" in i for i in issues)
    assert any("lack an http" in i for i in issues)


def test_processed_dataset_file_exists_and_valid():
    assert config.PROCESSED_DATASET_PATH.exists(), (
        "Run: python scripts/generate_synthetic_dataset.py"
    )
    df = pd.read_csv(config.PROCESSED_DATASET_PATH)
    assert len(df) == 700
    assert validate_dataframe(df) == []
