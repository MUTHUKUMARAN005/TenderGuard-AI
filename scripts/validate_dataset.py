"""Validate the processed dataset and generate distribution charts.

Loads ``data/processed/tender_amendments.csv``, runs schema validation,
prints a summary, and writes Plotly charts (HTML) to ``reports/``:

- ``reports/category_distribution.html`` — bar chart, samples per category
- ``reports/data_origin.html`` — pie chart, synthetic vs real provenance
- ``reports/text_length.html`` — histogram of original/amended text length

Run from the project root::

    python scripts/validate_dataset.py

Exit code 0 = valid, 1 = validation failed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.dataset_schema import dataset_summary, validate_dataframe  # noqa: E402


def build_charts(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Build Plotly charts and save them as standalone HTML files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Category distribution (ordered by the canonical taxonomy).
    counts = (
        df["change_category"]
        .value_counts()
        .reindex(list(config.CHANGE_CATEGORIES))
        .fillna(0)
        .astype(int)
    )
    fig = px.bar(
        x=counts.index,
        y=counts.values,
        title="Tender Amendment Dataset — Samples per Change Category",
        labels={"x": "Change category", "y": "Sample count"},
        color=counts.index,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(xaxis_tickangle=-25, showlegend=False)
    p = out_dir / "category_distribution.html"
    fig.write_html(str(p), include_plotlyjs="cdn")
    saved.append(p)

    # 2. Provenance breakdown.
    origin = df["data_origin"].value_counts()
    fig2 = px.pie(
        values=origin.values,
        names=origin.index,
        title="Dataset Provenance (data_origin)",
        color_discrete_sequence=["#e67e22", "#2ecc71"],
    )
    p2 = out_dir / "data_origin.html"
    fig2.write_html(str(p2), include_plotlyjs="cdn")
    saved.append(p2)

    # 3. Text-length distribution.
    lengths = pd.DataFrame(
        {
            "length": pd.concat(
                [df["original_text"].astype(str).str.len(),
                 df["amended_text"].astype(str).str.len()]
            ),
            "field": (["original"] * len(df)) + (["amended"] * len(df)),
        }
    )
    fig3 = px.histogram(
        lengths,
        x="length",
        color="field",
        barmode="overlay",
        title="Clause Text Length Distribution (characters)",
        labels={"length": "Characters", "field": "Field"},
    )
    p3 = out_dir / "text_length.html"
    fig3.write_html(str(p3), include_plotlyjs="cdn")
    saved.append(p3)

    return saved


def main() -> int:
    print("=" * 70)
    print("TenderGuard AI — Phase 2: Dataset Validation & Visualisation")
    print("=" * 70)

    path = config.PROCESSED_DATASET_PATH
    if not path.exists():
        print(f"ERROR: processed dataset not found: {path}")
        print("Run `python scripts/generate_synthetic_dataset.py` first.")
        return 1

    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")

    issues = validate_dataframe(df)
    if issues:
        print("\nValidation FAILED:")
        for issue in issues:
            print(f"  - {issue}")
        return 1
    print("Validation: PASSED (no issues)")

    summary = dataset_summary(df)
    print("\nDataset summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    charts = build_charts(df, config.REPORTS_DIR)
    print("\nCharts written:")
    for chart in charts:
        print(f"  - {chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
