"""Phase 10 demo — run the full integration pipeline end-to-end.

Exercises src/integration/pipeline.run_pipeline on the bundled fixtures
and prints a structured summary, proving the phases 3→9 chain works as
one unit.

Run:  python scripts/run_pipeline_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.integration.pipeline import run_pipeline_on_paths  # noqa: E402


def main() -> None:
    print("Phase 10 — Full System Integration Demo")
    print("=" * 60)

    result = run_pipeline_on_paths(
        config.DATA_RAW_DIR / "fixture_tender_original.pdf",
        config.DATA_RAW_DIR / "fixture_tender_revised.pdf",
        mode="Revised Tender",
    )

    print(f"Mode: {result.mode}")
    print(f"Model used: {result.model_used}")
    print(f"Total changes: {len(result.records)}")
    print("-" * 60)
    for r in result.records:
        expl = result.explanations.get(r.change_id)
        terms = ", ".join(t.term for t in (expl.top_terms if expl else []))[:60]
        print(f"  {r.change_id} | {r.category} | {r.priority} | "
              f"conf={r.confidence} | review={r.review_required}")
        print(f"      action: {r.action}")
        if terms:
            print(f"      why:    {terms}")
    print("-" * 60)
    print("Warnings:", result.warnings or "none")
    print("Integration pipeline OK.")


if __name__ == "__main__":
    main()
