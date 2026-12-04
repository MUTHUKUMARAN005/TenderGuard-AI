"""Generate the synthetic demonstration dataset and preprocess it.

Pipeline:
  1. Generate 700 synthetic rows (100 per category) with
     ``src.ml.synthetic_generator`` -> ``data/training/synthetic_raw.csv``
  2. Clean with ``src.ml.preprocessing.clean_dataframe``
  3. Validate with ``src.ml.dataset_schema.validate_dataframe``
  4. Save processed dataset -> ``data/processed/tender_amendments.csv``

Run from the project root::

    python scripts/generate_synthetic_dataset.py

⚠️ The output is SYNTHETIC demonstration data. It is for development
and pipeline testing only and does not represent real government
procurement documents.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.dataset_schema import dataset_summary, validate_dataframe  # noqa: E402
from src.ml.preprocessing import clean_dataframe  # noqa: E402
from src.ml.synthetic_generator import generate_synthetic_dataset  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("TenderGuard AI — Phase 2: Synthetic Dataset Generation")
    print("=" * 70)
    print("⚠️  SYNTHETIC DEMONSTRATION DATA — not real procurement records.\n")

    # Step 1: generate raw synthetic data.
    raw = generate_synthetic_dataset()
    config.SYNTHETIC_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(config.SYNTHETIC_RAW_PATH, index=False)
    print(f"[1/4] Raw synthetic rows: {len(raw)} -> {config.SYNTHETIC_RAW_PATH}")

    # Step 2: preprocess.
    cleaned, report = clean_dataframe(raw)
    print(f"[2/4] Preprocessing report: {report}")

    # Step 3: validate.
    issues = validate_dataframe(cleaned)
    if issues:
        print("[3/4] Validation issues:")
        for issue in issues:
            print(f"      - {issue}")
        print("Dataset FAILED validation; not saved.")
        return 1
    print("[3/4] Validation: PASSED (no issues)")

    # Step 4: save processed dataset.
    config.PROCESSED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(config.PROCESSED_DATASET_PATH, index=False)
    print(f"[4/4] Processed dataset saved -> {config.PROCESSED_DATASET_PATH}")

    summary = dataset_summary(cleaned)
    print("\nDataset summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
