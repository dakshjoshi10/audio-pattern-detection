"""SQLAlchemy declarative base and shared UTC timestamp / UUID column utilities."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_uuid() -> uuid.UUID:
    """Generate a random UUIDv4."""
    return uuid.uuid4()


class Base(DeclarativeBase):
    """Base ORM class for all Phase 8 PostgreSQL models."""

    type_annotation_map = {
        uuid.UUID: UUID(as_uuid=True),
        datetime: DateTime(timezone=True),
    }
