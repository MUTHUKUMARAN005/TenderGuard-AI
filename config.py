"""TenderGuard AI — central configuration.

All filesystem paths are built with :mod:`pathlib` so the project runs
unchanged on Windows, Linux and macOS. Nothing in this module performs
I/O beyond resolving paths; importing it is side-effect free.

Phase 1 scope: paths, taxonomy, limits and app metadata only.
Later phases add model / database settings here without breaking imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Base directory: the folder containing this file (project root).
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Directory layout (created by setup / Phase 1 scaffolding).
# ---------------------------------------------------------------------------
SRC_DIR: Path = BASE_DIR / "src"
DATA_DIR: Path = BASE_DIR / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
DATA_TRAINING_DIR: Path = DATA_DIR / "training"
MODELS_DIR: Path = BASE_DIR / "models"
DATABASE_DIR: Path = BASE_DIR / "database"
REPORTS_DIR: Path = BASE_DIR / "reports"
TESTS_DIR: Path = BASE_DIR / "tests"
DOCS_DIR: Path = BASE_DIR / "docs"

# Default SQLite file (created in Phase 7; path reserved here for stability).
DATABASE_PATH: Path = DATABASE_DIR / "tender_guard.db"

# Default trained-model artifact (created in Phase 5).
MODEL_PATH: Path = MODELS_DIR / "tender_classifier.joblib"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"

# ML training settings (Phase 5).
RANDOM_SEED: int = 42
TEST_FRACTION: float = 0.20   # fraction of tender groups held out as test
VAL_FRACTION: float = 0.20    # fraction of remaining groups used as validation
LOW_CONFIDENCE_THRESHOLD: float = 0.50  # below this → manual review flag

# ---------------------------------------------------------------------------
# Dataset paths (Phase 2). Raw synthetic data lives in data/training/;
# the cleaned, validated dataset used for training lives in data/processed/.
# ---------------------------------------------------------------------------
SYNTHETIC_RAW_PATH: Path = DATA_TRAINING_DIR / "synthetic_raw.csv"
PROCESSED_DATASET_PATH: Path = DATA_PROCESSED_DIR / "tender_amendments.csv"
ANNOTATION_TEMPLATE_PATH: Path = DATA_TRAINING_DIR / "annotation_template.csv"

# Dataset schema (FRD §6.2 — Training sample entity).
DATASET_COLUMNS: tuple[str, ...] = (
    "tender_id",
    "amendment_id",
    "original_text",
    "amended_text",
    "change_category",
    "source_url",
    "data_origin",
    "annotation_status",
)

# Allowed provenance / annotation values. Synthetic records must always be
# labelled "synthetic" and must never be presented as real procurement data.
DATA_ORIGINS: tuple[str, ...] = ("synthetic", "real")
ANNOTATION_STATUSES: tuple[str, ...] = (
    "verified",
    "pending_review",
    "synthetic_unverified",
)

# ---------------------------------------------------------------------------
# Classification taxonomy (FRD §2.3) — single source of truth.
# ---------------------------------------------------------------------------
CHANGE_CATEGORIES: tuple[str, ...] = (
    "Deadline Change",
    "Document Requirement Change",
    "Eligibility Change",
    "Financial Change",
    "Technical Specification Change",
    "Contract Condition Change",
    "Other Change",
)

# Business-impact priorities (FRD §4.2).
IMPACT_PRIORITIES: tuple[str, ...] = ("Critical", "High", "Medium", "Low")

# Supported analysis modes (FRD §3.2).
ANALYSIS_MODES: tuple[str, ...] = ("Revised Tender", "Standalone Corrigendum")

# ---------------------------------------------------------------------------
# Comparison thresholds (Phase 4 — FRD §3.2).
# ---------------------------------------------------------------------------
# Minimum TF-IDF cosine similarity for two clause units to be matched.
SIMILARITY_MATCH_THRESHOLD: float = 0.30
# Matches scoring below this are flagged for manual review (FR-09).
REVIEW_SCORE_THRESHOLD: float = 0.60
# If the top two candidates for a unit differ by less than this margin,
# the match is ambiguous and flagged for review.
AMBIGUITY_MARGIN: float = 0.05

# ---------------------------------------------------------------------------
# Input limits (FRD NFR-02 — proposed defaults, configurable).
# ---------------------------------------------------------------------------
MAX_FILE_SIZE_MB: int = 25
MAX_PAGES_PER_DOCUMENT: int = 200
ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf",)


@dataclass(frozen=True)
class AppSettings:
    """Immutable application settings loaded from :mod:`config` constants."""

    app_name: str = "TenderGuard AI"
    app_subtitle: str = (
        "Intelligent Tender Amendment Classification and Business "
        "Impact Detection Using Natural Language Processing "
        "and Machine Learning"
    )
    version: str = "0.1.0-phase1"
    base_dir: Path = BASE_DIR
    data_dir: Path = DATA_DIR
    models_dir: Path = MODELS_DIR
    database_dir: Path = DATABASE_DIR
    reports_dir: Path = REPORTS_DIR
    categories: tuple[str, ...] = CHANGE_CATEGORIES
    priorities: tuple[str, ...] = IMPACT_PRIORITIES
    modes: tuple[str, ...] = ANALYSIS_MODES
    max_file_size_mb: int = MAX_FILE_SIZE_MB
    max_pages: int = MAX_PAGES_PER_DOCUMENT
    allowed_extensions: tuple[str, ...] = ALLOWED_EXTENSIONS


def get_settings() -> AppSettings:
    """Return the default application settings."""
    return AppSettings()


def ensure_directories() -> list[Path]:
    """Create all project directories if missing; return the list created/checked.

    Safe to call repeatedly (idempotent). Used by the System Status page
    and by tests so a fresh clone can self-heal its folder layout.
    """
    required = [
        SRC_DIR,
        SRC_DIR / "document_processing",
        SRC_DIR / "comparison",
        SRC_DIR / "ml",
        SRC_DIR / "impact",
        SRC_DIR / "database",
        SRC_DIR / "reporting",
        SRC_DIR / "utils",
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        DATA_TRAINING_DIR,
        MODELS_DIR,
        DATABASE_DIR,
        REPORTS_DIR,
        TESTS_DIR,
        DOCS_DIR,
    ]
    for directory in required:
        directory.mkdir(parents=True, exist_ok=True)
    return required


def directory_status() -> dict[str, bool]:
    """Return ``{relative_path: exists}`` for every required directory."""
    checked = [
        SRC_DIR,
        DATA_DIR,
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        DATA_TRAINING_DIR,
        MODELS_DIR,
        DATABASE_DIR,
        REPORTS_DIR,
        TESTS_DIR,
        DOCS_DIR,
    ]
    return {str(p.relative_to(BASE_DIR)): p.exists() for p in checked}
