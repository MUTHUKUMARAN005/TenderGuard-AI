"""Phase 8 tests — UI helpers and app structure.

Streamlit pages themselves are verified by launching the app
(see PHASE8_GUIDE); these tests cover the pure logic behind them.

Run:  pytest tests/ -v
"""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.utils.ui_helpers import (  # noqa: E402
    compute_kpis,
    filter_records,
    highlight_diff,
    records_to_dataframe,
)


def _fake_records():
    from src.impact.recommendation_engine import ImpactRecord
    return [
        ImpactRecord("CHG-0001", "Deadline Change", 0.9, "Critical",
                     "r", "DL-SHORTEN", "a", "u", True, "o", "n", 1, 1),
        ImpactRecord("CHG-0002", "Financial Change", 0.8, "High",
                     "r", "FIN-UP", "a", "u", False, "o", "n", 2, 2),
        ImpactRecord("CHG-0003", "Other Change", None, "Low",
                     "r", "OTH-GENERIC", "a", "u", False, "o", "n", 1, 1),
    ]


def test_highlight_diff_marks_changes():
    orig_html, amend_html = highlight_diff(
        "The EMD is Rs. 50,000/- payable.",
        "The EMD is Rs. 1,00,000/- payable.",
    )
    assert "diff-del" in orig_html and "50,000" in orig_html
    assert "diff-add" in amend_html and "1,00,000" in amend_html
    # HTML escaping: no raw tags from input survive.
    o2, _ = highlight_diff("<script>", "x")
    assert "<script>" not in o2


def test_compute_kpis():
    kpis = compute_kpis(_fake_records())
    assert kpis["total"] == 3
    assert kpis["critical"] == 1
    assert kpis["critical_high"] == 2
    assert kpis["review_required"] == 1
    assert kpis["by_category"]["Deadline Change"] == 1


def test_filter_records():
    records = _fake_records()
    assert len(filter_records(records, categories=["Deadline Change"])) == 1
    assert len(filter_records(records, priorities=["High", "Low"])) == 2
    assert len(filter_records(records, review_only=True)) == 1
    assert len(filter_records(records)) == 3


def test_records_to_dataframe():
    df = records_to_dataframe(_fake_records())
    assert len(df) == 3
    assert "Category" in df.columns and "Action" in df.columns


def test_app_compiles_and_has_all_pages():
    app_path = PROJECT_ROOT / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    source = app_path.read_text(encoding="utf-8")
    for page in ("Home Dashboard", "Upload Tender Documents",
                 "Amendment Comparison", "AI Classification Results",
                 "Business Impact Analysis", "Supplier Profile",
                 "Model Performance", "Analysis History",
                 "User Feedback", "About Project"):
        assert page in source, f"Missing page: {page}"
