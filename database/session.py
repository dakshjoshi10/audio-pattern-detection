"""PostgreSQL connection engine, session factory, and strict fail-closed health helpers."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Generator, Optional

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from core.config import get_config


class DatabaseConfigurationError(RuntimeError):
    """Raised when full_platform mode is active without a valid PostgreSQL configuration."""


@lru_cache(maxsize=4)
def get_engine(database_url: Optional[str] = None) -> Engine:
    """Create (and pool-cache) a SQLAlchemy PostgreSQL engine; fails closed if missing."""
    url = (database_url or get_config().database_url or "").strip()
    if not url:
        raise DatabaseConfigurationError(
            "DATABASE_URL is required for full_platform PostgreSQL operations. "
            "Set DATABASE_URL or switch APP_MODE=standalone."
        )
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    if not url.startswith("postgresql"):
        raise DatabaseConfigurationError(
            "Full-platform database requires PostgreSQL; unsupported non-PostgreSQL DATABASE_URL rejected."
        )
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        future=True,
    )


def get_session_factory(database_url: Optional[str] = None) -> sessionmaker[Session]:
    engine = get_engine(database_url)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


@contextmanager
def db_session_scope(database_url: Optional[str] = None) -> Generator[Session, None, None]:
    """Transactional session scope with explicit rollback on exceptions."""
    factory = get_session_factory(database_url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database_health(database_url: Optional[str] = None) -> tuple[bool, str]:
    """Execute lightweight SELECT 1 health check against PostgreSQL."""
    try:
        eng = get_engine(database_url)
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
