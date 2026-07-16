"""
Database session management.

Single source of truth for the SQLAlchemy engine and session factory.
Repositories and services never construct their own engine/session —
they depend on `get_db` (FastAPI dependency) or `SessionLocal`
(scripts/tests) from here.

Driver-agnostic: works with SQLite in development and PostgreSQL in
production purely based on `settings.database.url` (Phase 1 config),
no code changes required when switching.
"""

from __future__ import annotations

import logging
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config.settings import settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Base class for all ORM models (added in Phase 8)."""


def _build_engine():
    connect_args = {}
    if settings.database.driver == "sqlite":
        # Required for SQLite when accessed from multiple threads,
        # which FastAPI's threadpool-backed sync endpoints will do.
        connect_args["check_same_thread"] = False
        settings.database.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    return create_engine(
        settings.database.url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )


engine = _build_engine()

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    future=True,
)


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that yields a request-scoped SQLAlchemy
    session and guarantees it is closed afterwards, even on error.
    """
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """
    Create all tables known to `Base.metadata`.

    A no-op until Phase 8 introduces ORM models, but wired in now so
    the startup sequence doesn't need to change later. Production
    deployments should prefer Alembic migrations over this (added
    alongside the real schema in Phase 8).
    """
    logger.info("Initializing database schema (driver=%s)", settings.database.driver)
    Base.metadata.create_all(bind=engine)
