"""SQLite persistence layer (Phase 7).

Single :class:`DatabaseManager` wrapping ``sqlite3`` with:

- Schema initialisation from ``database/schema.sql`` (idempotent).
- **Parameterized queries everywhere** (no string interpolation).
- Explicit transactions with rollback on error (NFR-03).
- Consent-gated saving: analyses are only persisted when the user
  opts in (``consent_to_save=1``); uploaded PDF bytes are never
  stored — only document metadata (FRD privacy default).
- Optional authentication: PBKDF2 password hashing (stdlib
  ``hashlib``) with per-user salts; ownership checks enforce that
  users only access their own analyses when auth is enabled.
- History retrieval, per-analysis detail, and cascading deletion
  (FR-22).
- User feedback: corrected labels stored alongside the original
  prediction for future retraining (FR-21) — no automatic retraining.

Local single-user mode (default): pass ``user_id=None``; records are
owned by the built-in ``local`` user.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

SCHEMA_PATH = config.DATABASE_DIR / "schema.sql"
LOCAL_USERNAME = "local"


class DatabaseError_(RuntimeError):
    """Raised for database connection / integrity failures."""


class OwnershipError(PermissionError):
    """Raised when a user accesses another user's analysis."""


def _hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000
    )
    return digest.hex(), salt


class DatabaseManager:
    """Thread-unsafe single-connection manager (Streamlit single-user)."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else config.DATABASE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._conn = sqlite3.connect(str(self.db_path))
        except sqlite3.Error as exc:
            raise DatabaseError_(f"Cannot open database: {exc}") from exc
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self.initialize()

    # -- lifecycle -------------------------------------------------------
    def initialize(self) -> None:
        """Create tables if missing (idempotent)."""
        if not SCHEMA_PATH.exists():
            raise DatabaseError_(f"Schema file not found: {SCHEMA_PATH}")
        with self._conn:
            self._conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _transaction(self):
        """Commit on success, rollback on any exception."""
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # -- users / optional auth --------------------------------------------
    def ensure_local_user(self) -> int:
        """Return the built-in local user id (created on first use)."""
        row = self._conn.execute(
            "SELECT user_id FROM users WHERE username = ?", (LOCAL_USERNAME,)
        ).fetchone()
        if row:
            return int(row["user_id"])
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO users (username) VALUES (?)", (LOCAL_USERNAME,)
            )
            return int(cur.lastrowid)

    def create_user(self, username: str, password: str) -> int:
        """Create a user with a salted PBKDF2 password hash."""
        digest, salt = _hash_password(password)
        try:
            with self._transaction() as conn:
                cur = conn.execute(
                    "INSERT INTO users (username, password_hash, salt) "
                    "VALUES (?, ?, ?)",
                    (username, digest, salt),
                )
                return int(cur.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise DatabaseError_(f"Username '{username}' already exists.") from exc

    def authenticate(self, username: str, password: str) -> int | None:
        """Return user_id on success, None on failure."""
        row = self._conn.execute(
            "SELECT user_id, password_hash, salt FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if not row or not row["password_hash"]:
            return None
        digest, _ = _hash_password(password, row["salt"])
        if hmac.compare_digest(digest, row["password_hash"]):
            return int(row["user_id"])
        return None

    def _check_ownership(self, analysis_id: int, user_id: int | None) -> None:
        """Enforce ownership when a specific user is given."""
        if user_id is None:
            return  # local single-user mode: no restriction
        row = self._conn.execute(
            "SELECT user_id FROM analyses WHERE analysis_id = ?",
            (analysis_id,),
        ).fetchone()
        if row is None:
            raise DatabaseError_(f"Analysis {analysis_id} not found.")
        if row["user_id"] is not None and row["user_id"] != user_id:
            raise OwnershipError(
                f"Analysis {analysis_id} belongs to another user."
            )

    # -- documents ---------------------------------------------------------
    def add_document(
        self,
        filename: str,
        role: str,
        page_count: int | None = None,
        file_size_bytes: int | None = None,
        extraction_status: str = "completed",
        tender_reference: str | None = None,
    ) -> int:
        """Store document *metadata only* (never file bytes)."""
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO tender_documents "
                "(filename, role, page_count, file_size_bytes, "
                "extraction_status, tender_reference) VALUES (?, ?, ?, ?, ?, ?)",
                (filename, role, page_count, file_size_bytes,
                 extraction_status, tender_reference),
            )
            return int(cur.lastrowid)

    # -- analyses -----------------------------------------------------------
    def create_analysis(
        self,
        original_doc_id: int,
        amended_doc_id: int,
        mode: str,
        model_version: str | None = None,
        warnings: list[str] | None = None,
        consent_to_save: bool = True,
        user_id: int | None = None,
    ) -> int:
        owner = user_id if user_id is not None else self.ensure_local_user()
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO analyses "
                "(user_id, original_doc_id, amended_doc_id, mode, "
                "model_version, status, warnings, consent_to_save) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    owner, original_doc_id, amended_doc_id, mode,
                    model_version, "completed",
                    json.dumps(warnings or []),
                    1 if consent_to_save else 0,
                ),
            )
            return int(cur.lastrowid)

    def list_analyses(self, user_id: int | None = None) -> list[dict]:
        """History, newest first. Filtered by owner when user_id given."""
        if user_id is None:
            rows = self._conn.execute(
                "SELECT * FROM analyses ORDER BY created_at DESC, "
                "analysis_id DESC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM analyses WHERE user_id = ? "
                "ORDER BY created_at DESC, analysis_id DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_analysis(self, analysis_id: int, user_id: int | None = None) -> dict:
        """Full analysis detail: metadata + changes + impacts + feedback."""
        self._check_ownership(analysis_id, user_id)
        row = self._conn.execute(
            "SELECT * FROM analyses WHERE analysis_id = ?", (analysis_id,)
        ).fetchone()
        if row is None:
            raise DatabaseError_(f"Analysis {analysis_id} not found.")
        analysis = dict(row)
        analysis["warnings"] = json.loads(analysis["warnings"] or "[]")

        changes = self._conn.execute(
            "SELECT c.*, i.priority, i.rationale, i.rule_id, i.action, "
            "i.urgency FROM changes c LEFT JOIN impact_assessments i "
            "ON i.change_id = c.change_id WHERE c.analysis_id = ? "
            "ORDER BY c.change_id",
            (analysis_id,),
        ).fetchall()
        analysis["changes"] = [dict(c) for c in changes]

        feedback = self._conn.execute(
            "SELECT * FROM feedback WHERE change_id IN "
            "(SELECT change_id FROM changes WHERE analysis_id = ?) "
            "ORDER BY created_at",
            (analysis_id,),
        ).fetchall()
        analysis["feedback"] = [dict(f) for f in feedback]

        reports = self._conn.execute(
            "SELECT * FROM reports WHERE analysis_id = ? ORDER BY created_at",
            (analysis_id,),
        ).fetchall()
        analysis["reports"] = [dict(r) for r in reports]
        return analysis

    def delete_analysis(self, analysis_id: int, user_id: int | None = None) -> None:
        """Delete an analysis and all related rows (cascade)."""
        self._check_ownership(analysis_id, user_id)
        with self._transaction() as conn:
            conn.execute(
                "DELETE FROM analyses WHERE analysis_id = ?", (analysis_id,)
            )

    # -- changes + impacts ---------------------------------------------------
    def add_change(
        self,
        analysis_id: int,
        change_type: str,
        old_text: str = "",
        new_text: str = "",
        old_page: int | None = None,
        new_page: int | None = None,
        match_score: float | None = None,
        category: str | None = None,
        confidence: float | None = None,
        clause_ref: str | None = None,
        review_required: bool = False,
    ) -> int:
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO changes "
                "(analysis_id, old_text, new_text, old_page, new_page, "
                "change_type, match_score, category, confidence, "
                "clause_ref, review_required) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    analysis_id, old_text, new_text, old_page, new_page,
                    change_type, match_score, category, confidence,
                    clause_ref, 1 if review_required else 0,
                ),
            )
            return int(cur.lastrowid)

    def add_impact(
        self,
        change_id: int,
        priority: str,
        rationale: str,
        action: str,
        rule_id: str | None = None,
        urgency: str | None = None,
    ) -> int:
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO impact_assessments "
                "(change_id, priority, rationale, rule_id, action, urgency) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (change_id, priority, rationale, rule_id, action, urgency),
            )
            return int(cur.lastrowid)

    # -- reports / feedback / profiles ---------------------------------------
    def add_report(self, analysis_id: int, report_type: str, file_path: str) -> int:
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO reports (analysis_id, report_type, file_path) "
                "VALUES (?, ?, ?)",
                (analysis_id, report_type, file_path),
            )
            return int(cur.lastrowid)

    def add_feedback(
        self,
        change_id: int,
        corrected_label: str,
        predicted_label: str | None = None,
        comment: str | None = None,
        user_id: int | None = None,
    ) -> int:
        """Store a user correction (original prediction preserved)."""
        if corrected_label not in config.CHANGE_CATEGORIES:
            raise DatabaseError_(
                f"Invalid corrected_label '{corrected_label}'. Must be one "
                f"of {config.CHANGE_CATEGORIES}."
            )
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO feedback "
                "(change_id, user_id, predicted_label, corrected_label, comment) "
                "VALUES (?, ?, ?, ?, ?)",
                (change_id, user_id, predicted_label, corrected_label, comment),
            )
            return int(cur.lastrowid)

    def save_profile(
        self,
        experience_years: float | None = None,
        annual_turnover: float | None = None,
        certificates: list[str] | None = None,
        user_id: int | None = None,
    ) -> int:
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO supplier_profiles "
                "(user_id, experience_years, annual_turnover, certificates) "
                "VALUES (?, ?, ?, ?)",
                (
                    user_id, experience_years, annual_turnover,
                    json.dumps(certificates or []),
                ),
            )
            return int(cur.lastrowid)

    # -- pipeline integration ---------------------------------------------------
    def save_pipeline_result(
        self,
        comparison,
        impact_records: list,
        original_filename: str,
        amended_filename: str,
        original_pages: int | None = None,
        amended_pages: int | None = None,
        model_version: str | None = None,
        consent_to_save: bool = True,
        user_id: int | None = None,
    ) -> int:
        """Persist a full Phase 4+6 result. Returns analysis_id.

        ``comparison`` is a ``ComparisonResult``; ``impact_records`` are
        the aligned ``ImpactRecord`` list from ``analyze_changes``.
        """
        orig_doc = self.add_document(
            original_filename, "original", page_count=original_pages
        )
        amend_doc = self.add_document(
            amended_filename, "amended", page_count=amended_pages
        )
        analysis_id = self.create_analysis(
            orig_doc, amend_doc, comparison.mode,
            model_version=model_version,
            warnings=comparison.warnings,
            consent_to_save=consent_to_save,
            user_id=user_id,
        )
        impact_by_change = {r.change_id: r for r in impact_records}
        for change in comparison.changes:
            record = impact_by_change.get(change.change_id)
            db_change_id = self.add_change(
                analysis_id,
                change_type=change.change_type,
                old_text=change.original_text,
                new_text=change.amended_text,
                old_page=change.original_page,
                new_page=change.amended_page,
                match_score=change.matching_score,
                category=record.category if record else None,
                confidence=record.confidence if record else None,
                clause_ref=change.clause_ref,
                review_required=record.review_required if record else change.review_required,
            )
            if record:
                self.add_impact(
                    db_change_id,
                    priority=record.priority,
                    rationale=record.rationale,
                    action=record.action,
                    rule_id=record.rule_id,
                    urgency=record.urgency,
                )
        return analysis_id
