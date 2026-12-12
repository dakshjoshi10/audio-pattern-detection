"""Flask application configuration validation (fail-closed in full_platform mode)."""

from __future__ import annotations

from core.config import AppConfig, get_config


def validate_backend_runtime(cfg: AppConfig | None = None) -> AppConfig:
    c = cfg or get_config()
    if not c.database_url:
        raise RuntimeError("DATABASE_URL is not configured. Flask full_platform API refuses to start without PostgreSQL.")
    sec = (c.jwt_secret_key or c.secret_key or "").strip()
    if sec in {"", "change-this-in-production", "change-this-jwt-secret-in-production"} or len(sec) < 24:
        raise RuntimeError("A secure non-placeholder JWT_SECRET_KEY / SECRET_KEY (>=24 chars) is required.")
    return c
