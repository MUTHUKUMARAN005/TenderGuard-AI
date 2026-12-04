"""Demo: save a full pipeline result, reload it, add feedback, delete.

Run from the project root::

    python scripts/generate_fixture_pdfs.py   # first time only
    python scripts/train_model.py             # first time only
    python scripts/demo_database.py

Uses a throwaway database (``database/demo.db``) so the real
``tender_guard.db`` is untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.comparison.document_comparator import compare_documents  # noqa: E402
from src.database.db_manager import DatabaseManager  # noqa: E402
from src.document_processing.pdf_extractor import extract_text_from_pdf  # noqa: E402
from src.document_processing.text_preprocessor import preprocess_document  # noqa: E402
from src.impact.recommendation_engine import analyze_changes  # noqa: E402

DEMO_DB = config.DATABASE_DIR / "demo.db"


def _load(name: str):
    return preprocess_document(
        extract_text_from_pdf(config.DATA_RAW_DIR / name)
    )


def main() -> int:
    if DEMO_DB.exists():
        DEMO_DB.unlink()
    db = DatabaseManager(DEMO_DB)
    print(f"Database: {DEMO_DB}")

    original = _load("fixture_tender_original.pdf")
    revised = _load("fixture_tender_revised.pdf")
    comparison = compare_documents(original, revised, mode="Revised Tender")
    records = analyze_changes(comparison.changes)

    analysis_id = db.save_pipeline_result(
        comparison, records,
        original_filename="fixture_tender_original.pdf",
        amended_filename="fixture_tender_revised.pdf",
        model_version="tgai-clf-v1",
    )
    print(f"Saved analysis_id={analysis_id} with {len(records)} changes.")

    history = db.list_analyses()
    print(f"History entries: {len(history)}")

    detail = db.get_analysis(analysis_id)
    print(f"Reloaded: {len(detail['changes'])} changes, "
          f"first priority={detail['changes'][0]['priority']}")

    # Feedback: correct the first change's label.
    first = detail["changes"][0]
    fb_id = db.add_feedback(
        change_id=first["change_id"],
        corrected_label="Eligibility Change",
        predicted_label=first["category"],
        comment="Demo correction",
    )
    print(f"Feedback saved: feedback_id={fb_id}")

    # Auth demo: create + authenticate a user.
    uid = db.create_user("demo_user", "demo_password_123")
    assert db.authenticate("demo_user", "demo_password_123") == uid
    assert db.authenticate("demo_user", "wrong") is None
    print("Auth demo: create + login + wrong-password rejection OK.")

    db.delete_analysis(analysis_id)
    print(f"After deletion, history entries: {len(db.list_analyses())}")
    db.close()
    print("Demo complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
