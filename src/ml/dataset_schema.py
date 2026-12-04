"""Dataset schema and validation for tender amendment classification.

Defines the canonical CSV schema (FRD §6.2 — Training sample entity),
allowed values, and a validator that reports every problem found in a
dataset without raising on the first error.

Schema columns
--------------
tender_id         Group identifier for one tender (used for grouped
                  train/test splitting so no tender leaks across folds).
amendment_id      Unique identifier for one amendment record.
original_text     Clause text before the amendment.
amended_text      Clause text after the amendment.
change_category   One of the 7 categories in ``config.CHANGE_CATEGORIES``.
source_url        Portal URL the pair was collected from
                  ("N/A — synthetic demonstration data" for synthetic rows).
data_origin       "synthetic" or "real". Synthetic rows must never be
                  presented as real government procurement documents.
annotation_status "verified" | "pending_review" | "synthetic_unverified".
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

REQUIRED_COLUMNS: tuple[str, ...] = config.DATASET_COLUMNS
VALID_CATEGORIES: frozenset[str] = frozenset(config.CHANGE_CATEGORIES)
VALID_ORIGINS: frozenset[str] = frozenset(config.DATA_ORIGINS)
VALID_STATUSES: frozenset[str] = frozenset(config.ANNOTATION_STATUSES)

SYNTHETIC_SOURCE_URL = "N/A — synthetic demonstration data"


def validate_dataframe(df: pd.DataFrame) -> list[str]:
    """Validate a dataset DataFrame against the schema.

    Returns a list of human-readable issue strings. An empty list means
    the dataset is valid. Never raises for data problems — only for a
    non-DataFrame input.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

    issues: list[str] = []

    # 1. Required columns present (and no unexpected columns).
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        issues.append(f"Missing required columns: {missing}")
        # Further checks need the columns; report and stop.
        return issues
    extra = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    if extra:
        issues.append(f"Unexpected columns (ignored by training): {extra}")

    if df.empty:
        issues.append("Dataset is empty (0 rows).")
        return issues

    # 2. Missing / blank values in required fields.
    for col in REQUIRED_COLUMNS:
        blank = df[col].isna() | (df[col].astype(str).str.strip() == "")
        count = int(blank.sum())
        if count:
            issues.append(f"Column '{col}' has {count} missing/blank value(s).")

    # 3. Category labels must belong to the 7-category taxonomy.
    bad_cats = sorted(set(df["change_category"].dropna().unique()) - VALID_CATEGORIES)
    if bad_cats:
        issues.append(f"Invalid change_category value(s): {bad_cats}")

    # 4. Provenance / annotation values.
    bad_origins = sorted(set(df["data_origin"].dropna().unique()) - VALID_ORIGINS)
    if bad_origins:
        issues.append(f"Invalid data_origin value(s): {bad_origins}")
    bad_statuses = sorted(set(df["annotation_status"].dropna().unique()) - VALID_STATUSES)
    if bad_statuses:
        issues.append(f"Invalid annotation_status value(s): {bad_statuses}")

    # 5. Synthetic rows must be labelled honestly.
    synth = df[df["data_origin"] == "synthetic"]
    if not synth.empty:
        bad_status = synth[synth["annotation_status"] != "synthetic_unverified"]
        if not bad_status.empty:
            issues.append(
                f"{len(bad_status)} synthetic row(s) do not use "
                "annotation_status='synthetic_unverified'."
            )
        bad_url = synth[
            synth["source_url"].astype(str).str.startswith("http")
        ]
        if not bad_url.empty:
            issues.append(
                f"{len(bad_url)} synthetic row(s) carry a real-looking "
                "source_url; synthetic rows must not cite a portal URL."
            )

    # 6. Real rows must cite a source.
    real = df[df["data_origin"] == "real"]
    if not real.empty:
        no_url = real[
            ~real["source_url"].astype(str).str.startswith("http")
        ]
        if not no_url.empty:
            issues.append(
                f"{len(no_url)} real row(s) lack an http(s) source_url."
            )

    # 7. Unique amendment IDs.
    dup_ids = df[df.duplicated(subset=["amendment_id"], keep=False)]
    if not dup_ids.empty:
        issues.append(
            f"{dup_ids['amendment_id'].nunique()} amendment_id(s) appear "
            f"more than once ({len(dup_ids)} rows affected)."
        )

    # 8. Exact duplicate records.
    dup_rows = int(df.duplicated(subset=list(REQUIRED_COLUMNS)).sum())
    if dup_rows:
        issues.append(f"{dup_rows} exact duplicate row(s) found.")

    # 9. Original and amended text must differ (a no-change row is useless
    #    for supervised training).
    same = df[
        df["original_text"].astype(str).str.strip()
        == df["amended_text"].astype(str).str.strip()
    ]
    if not same.empty:
        issues.append(
            f"{len(same)} row(s) have identical original/amended text."
        )

    # 10. Tender grouping sanity: at least 2 tenders for a grouped split.
    n_tenders = df["tender_id"].nunique()
    if n_tenders < 2:
        issues.append(
            f"Only {n_tenders} distinct tender_id(s); grouped evaluation "
            "needs at least 2 tenders."
        )

    return issues


def dataset_summary(df: pd.DataFrame) -> dict:
    """Return a JSON-serialisable summary of a validated dataset."""
    summary: dict = {
        "total_rows": int(len(df)),
        "distinct_tenders": int(df["tender_id"].nunique()),
        "category_counts": {
            str(k): int(v)
            for k, v in df["change_category"].value_counts().sort_index().items()
        },
        "data_origin_counts": {
            str(k): int(v)
            for k, v in df["data_origin"].value_counts().items()
        },
        "annotation_status_counts": {
            str(k): int(v)
            for k, v in df["annotation_status"].value_counts().items()
        },
        "avg_original_chars": float(df["original_text"].astype(str).str.len().mean()),
        "avg_amended_chars": float(df["amended_text"].astype(str).str.len().mean()),
    }
    return summary
