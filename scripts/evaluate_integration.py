"""Phase 10 — held-out measurement of the integrated system.

Reports change-detection (Phase 4) and ML classification (Phase 5)
metrics *separately*, plus the business-relevant measures required by
the task: important-change recall and false alerts per tender. Results
are written to reports/integration_metrics.json.

Run:  python scripts/evaluate_integration.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.integration import evaluation as ev  # noqa: E402


# Controlled clause-level pairs for change-detection evaluation.
DETECTION_PAIRS = [
    {"original_text": "Delivery within 45 days from purchase order.",
     "amended_text": "Delivery within 30 days from purchase order.",
     "expected_type": "modified"},
    {"original_text": "EMD of Rs. 50,000/- is payable.",
     "amended_text": "EMD of Rs. 1,00,000/- is payable.",
     "expected_type": "modified"},
    {"original_text": "Supply of Ordinary Portland Cement conforming to IS 269.",
     "amended_text": "", "expected_type": "removed"},
    {"original_text": "",
     "amended_text": "Third-party quality inspection certificate is mandatory.",
     "expected_type": "added"},
    {"original_text": "This clause is unchanged and stays the same.",
     "amended_text": "This clause is unchanged and stays the same.",
     "expected_type": "unchanged"},
]


def main() -> None:
    print("Phase 10 — Integration Evaluation (held-out measurement)")
    print("=" * 60)

    detection = ev.evaluate_change_detection(DETECTION_PAIRS, mode="Revised Tender")
    print("Change detection (separate from classification):")
    print(f"  detected changes: {detection['detected_changes']} "
          f"(expected {detection['expected_substantive_changes']}, "
          f"spurious {detection['spurious_changes']})")
    print(f"  unchanged pairs handled: {detection['unchanged_pairs']}")

    print("\nML classification on grouped held-out test split:")
    classification = ev.evaluate_classification()
    print(f"  test rows: {classification['n_test']} "
          f"across {classification['test_tenders']} tenders")
    print(f"  accuracy:      {classification['accuracy']}")
    print(f"  macro F1:      {classification['macro_f1']}")
    print(f"  important-change recall: {classification['important_change_recall']}")
    print(f"  false alerts per tender: {classification['false_alerts_per_tender']}")
    print(f"  data origin:  {classification['data_origin']}")

    report = {
        "generated_by": "scripts/evaluate_integration.py",
        "change_detection": detection,
        "classification": classification,
    }
    out = config.REPORTS_DIR / "integration_metrics.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
