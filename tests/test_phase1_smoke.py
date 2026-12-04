"""Phase 1 smoke tests — verify config, taxonomy and project layout.

Run:  pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


def test_taxonomy_has_seven_categories():
    assert len(config.CHANGE_CATEGORIES) == 7
    assert "Deadline Change" in config.CHANGE_CATEGORIES
    assert "Other Change" in config.CHANGE_CATEGORIES


def test_priorities_and_modes():
    assert config.IMPACT_PRIORITIES == ("Critical", "High", "Medium", "Low")
    assert "Revised Tender" in config.ANALYSIS_MODES
    assert "Standalone Corrigendum" in config.ANALYSIS_MODES


def test_paths_are_pathlib_and_under_base():
    assert isinstance(config.BASE_DIR, Path)
    for path in [
        config.DATA_DIR,
        config.MODELS_DIR,
        config.DATABASE_DIR,
        config.REPORTS_DIR,
    ]:
        assert isinstance(path, Path)
        assert config.BASE_DIR in path.parents or path.parent == config.BASE_DIR


def test_required_directories_exist():
    status = config.directory_status()
    assert status, "directory_status() returned empty"
    assert all(status.values()), f"Missing directories: {status}"


def test_ensure_directories_is_idempotent():
    created = config.ensure_directories()
    assert len(created) >= 10
    assert all(p.exists() for p in created)


def test_settings_defaults():
    settings = config.get_settings()
    assert settings.app_name == "TenderGuard AI"
    assert settings.max_file_size_mb == 25
    assert settings.max_pages == 200
    assert settings.allowed_extensions == (".pdf",)


def test_app_entrypoint_exists():
    assert (PROJECT_ROOT / "app.py").exists()
    assert (PROJECT_ROOT / "requirements.txt").exists()
    assert (PROJECT_ROOT / "README.md").exists()
