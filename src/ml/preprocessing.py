"""Preprocessing for the tender amendment dataset.

Handles, in order:
1. Missing-value handling (rows with blank critical fields are dropped
   and counted; ``source_url`` blanks become the synthetic marker).
2. Invalid-label handling (rows whose ``change_category`` is outside the
   7-category taxonomy are dropped and counted — never silently relabelled).
3. Text normalization (Unicode NFKC, whitespace collapsing, quote/dash
   canonicalisation) that **preserves** numbers, dates, negations
   ("not", "no", "without"), and monetary values ("₹", "Rs.", "%").
4. Duplicate removal (exact duplicates on all schema columns, then
   duplicate ``amendment_id`` keeping the first occurrence).

Every function is pure (no I/O) so it can be unit-tested in isolation.
``clean_dataframe`` returns the cleaned frame plus a report dict that
records exactly what was dropped and why — nothing is silently discarded.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.dataset_schema import SYNTHETIC_SOURCE_URL  # noqa: E402

VALID_CATEGORIES = frozenset(config.CHANGE_CATEGORIES)

# Characters canonicalised during normalization. Digits, commas, dots,
# %, ₹ and letters are deliberately untouched so values survive.
_QUOTE_MAP = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-", "\u00a0": " ",
    }
)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: object) -> str:
    """Normalize one text field without destroying semantic values.

    - Unicode NFKC (e.g. full-width digits → ASCII digits).
    - Curly quotes / en-dashes / non-breaking spaces canonicalised.
    - All whitespace runs collapsed to single spaces; ends stripped.
    - Numbers, dates, negations and monetary symbols are preserved.
    - ``None``/NaN become ``""``.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.translate(_QUOTE_MAP)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def _is_blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean a raw dataset DataFrame.

    Returns ``(cleaned_df, report)`` where ``report`` counts rows dropped
    at each step. The input frame is not modified.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}")

    report: dict = {
        "input_rows": int(len(df)),
        "dropped_missing_critical": 0,
        "dropped_invalid_category": 0,
        "dropped_exact_duplicates": 0,
        "dropped_duplicate_amendment_id": 0,
        "output_rows": 0,
    }

    work = df.copy()

    # Ensure all schema columns exist; add missing ones as blank so the
    # missing-value step below can drop/report them consistently.
    for col in config.DATASET_COLUMNS:
        if col not in work.columns:
            work[col] = ""

    # --- Step 1: strip + normalize text fields -------------------------
    for col in ("tender_id", "amendment_id", "original_text",
                "amended_text", "change_category", "data_origin",
                "annotation_status"):
        work[col] = work[col].apply(normalize_text)
    work["source_url"] = work["source_url"].apply(
        lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v))
        else str(v).strip()
    )

    # --- Step 2: drop rows missing critical fields ---------------------
    critical = ["tender_id", "amendment_id", "original_text",
                "amended_text", "change_category"]
    before = len(work)
    missing_mask = pd.Series(False, index=work.index)
    for col in critical:
        missing_mask = missing_mask | _is_blank(work[col])
    work = work[~missing_mask]
    report["dropped_missing_critical"] = int(before - len(work))

    # --- Step 3: drop rows with invalid category labels ----------------
    before = len(work)
    work = work[work["change_category"].isin(VALID_CATEGORIES)]
    report["dropped_invalid_category"] = int(before - len(work))

    # --- Step 4: defaults for provenance fields ------------------------
    work.loc[_is_blank(work["data_origin"]), "data_origin"] = "synthetic"
    work.loc[_is_blank(work["annotation_status"]), "annotation_status"] = (
        "synthetic_unverified"
    )
    work.loc[_is_blank(work["source_url"]), "source_url"] = SYNTHETIC_SOURCE_URL

    # --- Step 5: exact duplicates --------------------------------------
    before = len(work)
    work = work.drop_duplicates(subset=list(config.DATASET_COLUMNS))
    report["dropped_exact_duplicates"] = int(before - len(work))

    # --- Step 6: duplicate amendment_id (keep first) -------------------
    before = len(work)
    work = work.drop_duplicates(subset=["amendment_id"], keep="first")
    report["dropped_duplicate_amendment_id"] = int(before - len(work))

    # --- Step 7: canonical column order + reset index ------------------
    work = work[list(config.DATASET_COLUMNS)].reset_index(drop=True)
    report["output_rows"] = int(len(work))
    return work, report
