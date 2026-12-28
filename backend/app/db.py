"""SQLite database engine and session management."""

from collections.abc import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import ensure_directories, settings


class Base(DeclarativeBase):
    """Base class for SQLAlchemy ORM models."""


def _make_engine(database_url: str):
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args, future=True)


engine = _make_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
_configured_url = settings.database_url


def configure_database(database_url: str | None = None) -> None:
    """Dispose the current engine and rebind SessionLocal to a new database URL."""
    global engine, SessionLocal, _configured_url
    target_url = database_url or settings.database_url
    engine.dispose()
    engine = _make_engine(target_url)
    SessionLocal.configure(bind=engine)
    _configured_url = target_url


def _ensure_engine_current() -> None:
    if settings.database_url != _configured_url:
        configure_database(settings.database_url)


def init_db() -> None:
    """Create required storage directories and all database tables."""
    ensure_directories()
    _ensure_engine_current()
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session."""
    _ensure_engine_current()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
