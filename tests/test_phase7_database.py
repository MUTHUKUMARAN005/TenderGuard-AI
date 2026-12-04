"""Phase 7 tests — SQLite persistence, auth, feedback, deletion.

Uses an isolated temp database per test module (never the real DB).

Run:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.database.db_manager import (  # noqa: E402
    DatabaseError_,
    DatabaseManager,
    OwnershipError,
)


@pytest.fixture()
def db(tmp_path):
    manager = DatabaseManager(tmp_path / "test.db")
    yield manager
    manager.close()


def _seed_analysis(db: DatabaseManager) -> int:
    orig = db.add_document("orig.pdf", "original", page_count=3)
    amend = db.add_document("amend.pdf", "amended", page_count=3)
    aid = db.create_analysis(orig, amend, "Revised Tender")
    cid = db.add_change(
        aid, "modified", old_text="old", new_text="new",
        old_page=1, new_page=1, category="Deadline Change",
        confidence=0.9,
    )
    db.add_impact(cid, "Medium", "rationale", "action", rule_id="DL-EXTEND")
    return aid


def test_schema_tables_created(db):
    tables = {
        r[0]
        for r in db._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    for expected in ("users", "tender_documents", "analyses", "changes",
                     "impact_assessments", "reports", "feedback",
                     "supplier_profiles"):
        assert expected in tables


def test_save_and_reload(db):
    aid = _seed_analysis(db)
    detail = db.get_analysis(aid)
    assert len(detail["changes"]) == 1
    assert detail["changes"][0]["priority"] == "Medium"
    assert detail["changes"][0]["category"] == "Deadline Change"


def test_history_and_deletion_cascade(db):
    aid = _seed_analysis(db)
    assert len(db.list_analyses()) == 1
    db.delete_analysis(aid)
    assert db.list_analyses() == []
    # Related rows gone (cascade).
    n = db._conn.execute("SELECT COUNT(*) FROM changes").fetchone()[0]
    assert n == 0


def test_feedback_preserves_original_prediction(db):
    aid = _seed_analysis(db)
    cid = db.get_analysis(aid)["changes"][0]["change_id"]
    db.add_feedback(
        cid, corrected_label="Financial Change",
        predicted_label="Deadline Change", comment="reviewed",
    )
    detail = db.get_analysis(aid)
    assert len(detail["feedback"]) == 1
    assert detail["feedback"][0]["predicted_label"] == "Deadline Change"
    assert detail["feedback"][0]["corrected_label"] == "Financial Change"


def test_feedback_rejects_invalid_label(db):
    aid = _seed_analysis(db)
    cid = db.get_analysis(aid)["changes"][0]["change_id"]
    with pytest.raises(DatabaseError_):
        db.add_feedback(cid, corrected_label="Bogus Category")


def test_auth_hashing_and_ownership(db):
    uid = db.create_user("alice", "s3cret-password")
    assert db.authenticate("alice", "s3cret-password") == uid
    assert db.authenticate("alice", "wrong") is None
    # Password never stored in plaintext.
    row = db._conn.execute(
        "SELECT password_hash FROM users WHERE user_id = ?", (uid,)
    ).fetchone()
    assert "s3cret" not in row["password_hash"]

    # Alice's analysis is invisible/inaccessible to Bob.
    orig = db.add_document("o.pdf", "original")
    amend = db.add_document("a.pdf", "amended")
    aid = db.create_analysis(orig, amend, "Revised Tender", user_id=uid)
    bob = db.create_user("bob", "bob-password")
    assert db.list_analyses(user_id=bob) == []
    with pytest.raises(OwnershipError):
        db.get_analysis(aid, user_id=bob)


def test_pipeline_integration(db):
    from src.comparison.document_comparator import compare_documents
    from src.document_processing.pdf_extractor import extract_text_from_pdf
    from src.document_processing.text_preprocessor import preprocess_document
    from src.impact.recommendation_engine import analyze_changes

    raw = config.DATA_RAW_DIR
    original = preprocess_document(
        extract_text_from_pdf(raw / "fixture_tender_original.pdf")
    )
    revised = preprocess_document(
        extract_text_from_pdf(raw / "fixture_tender_revised.pdf")
    )
    comparison = compare_documents(original, revised, mode="Revised Tender")
    records = analyze_changes(comparison.changes)
    aid = db.save_pipeline_result(
        comparison, records, "orig.pdf", "rev.pdf", model_version="test-v1"
    )
    detail = db.get_analysis(aid)
    assert len(detail["changes"]) == len(records)
    assert all(c["priority"] for c in detail["changes"])
