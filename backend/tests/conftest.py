"""Shared pytest fixtures ensuring all tests run against an isolated temporary DB and storage."""

from pathlib import Path

import pytest

from app.config import settings
from app.db import configure_database, init_db
from app.main import rate_limiter


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect storage dirs and SQLite DB to tmp_path for every test so backend/data/ is never touched."""
    data_dir = tmp_path / "data"
    db_path = data_dir / "test_verityai.db"
    monkeypatch.setattr(settings, "data_dir", data_dir)
    monkeypatch.setattr(settings, "upload_dir", data_dir / "uploads")
    monkeypatch.setattr(settings, "thumbnail_dir", data_dir / "thumbnails")
    monkeypatch.setattr(settings, "database_url", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setattr(settings, "api_key", None)
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_per_minute", 1000)
    monkeypatch.setattr(settings, "upload_rate_limit_per_minute", 1000)
    rate_limiter.reset()
    configure_database(settings.database_url)
    init_db()
    yield
    configure_database("sqlite:///:memory:")
