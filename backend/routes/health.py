"""Health, readiness, OpenAPI specification, and public reference/language endpoints."""

from __future__ import annotations

from flask import Blueprint, jsonify

from core.config import get_config
from database.session import check_database_health
from engines.wellness_engine import load_wellness_research_catalog

health_bp = Blueprint("health_v1", __name__, url_prefix="/api/v1")


@health_bp.get("/health")
def health():
    cfg = get_config()
    return jsonify({"status": "ok", "service": "audio-pattern-detection-api", "version": cfg.app_version})


@health_bp.get("/ready")
def ready():
    cfg = get_config()
    db_ok, db_msg = check_database_health()
    redis_ok, redis_msg = False, "unchecked"
    try:
        import redis

        r = redis.Redis.from_url(cfg.redis_url, socket_connect_timeout=2)
        redis_ok = bool(r.ping())
        redis_msg = "ok" if redis_ok else "ping_failed"
    except Exception as exc:
        redis_msg = f"{type(exc).__name__}"

    overall_ok = db_ok and redis_ok
    return (
        jsonify(
            {
                "status": "ready" if overall_ok else "degraded",
                "database": {"ok": db_ok, "detail": db_msg if db_ok else "unavailable"},
                "redis": {"ok": redis_ok, "detail": redis_msg},
            }
        ),
        200 if overall_ok else 503,
    )


@health_bp.get("/settings/languages")
def languages():
    cfg = get_config()
    return jsonify(
        {
            "ui_languages": list(cfg.supported_ui_languages),
            "planned_ui_languages": list(cfg.planned_ui_languages),
            "translation_directions": ["en->hi", "en->gu", "hi->en", "hi->gu", "gu->en", "gu->hi"],
        }
    )


@health_bp.get("/wellness/catalog")
def wellness_catalog():
    cat = load_wellness_research_catalog()
    return jsonify(
        {
            "disclaimer": cat.get("medical_safety_statement"),
            "evidence_taxonomy": cat.get("evidence_taxonomy", []),
            "research_references": cat.get("research_references", []),
        }
    )


@health_bp.get("/openapi.json")
def openapi_spec():
    """Return OpenAPI 3.0.3 documentation for /api/v1/* endpoints."""
    paths = {
        "/api/v1/health": {"get": {"summary": "Liveness check", "responses": {"200": {"description": "OK"}}}},
        "/api/v1/ready": {"get": {"summary": "PostgreSQL and Redis readiness check", "responses": {"200": {"description": "Ready"}, "503": {"description": "Unavailable"}}}},
        "/api/v1/auth/register": {"post": {"summary": "Register standard user account"}},
        "/api/v1/auth/login": {"post": {"summary": "Authenticate and obtain JWT access + rotating refresh token"}},
        "/api/v1/auth/refresh": {"post": {"summary": "Rotate refresh token and issue fresh access token"}},
        "/api/v1/auth/logout": {"post": {"summary": "Revoke active session and JWT"}},
        "/api/v1/auth/me": {"get": {"summary": "Get current user"}, "patch": {"summary": "Update profile"}, "delete": {"summary": "Delete account & all files"}},
        "/api/v1/auth/change-password": {"post": {"summary": "Change password and revoke old sessions"}},
        "/api/v1/songs": {"post": {"summary": "Upload authorized audio file"}, "get": {"summary": "List user's persistent songs"}},
        "/api/v1/songs/{song_id}": {"get": {"summary": "Song metadata"}, "patch": {"summary": "Update title/tags"}, "delete": {"summary": "Delete song and storage assets"}},
        "/api/v1/songs/{song_id}/audio": {"get": {"summary": "Stream authorized song or separated stem"}},
        "/api/v1/songs/{song_id}/analyze": {"post": {"summary": "Submit background Celery analysis job"}},
        "/api/v1/batch-analyze": {"post": {"summary": "Upload or enqueue multi-track batch analysis"}},
        "/api/v1/batches/{batch_id}": {"get": {"summary": "Get batch progress & per-track status"}},
        "/api/v1/songs/{song_id}/analyses": {"get": {"summary": "List historical analysis runs"}},
        "/api/v1/songs/{song_id}/analysis": {"get": {"summary": "Retrieve consolidated analysis result"}},
        "/api/v1/jobs": {"get": {"summary": "List user background jobs"}},
        "/api/v1/jobs/{job_id}": {"get": {"summary": "Poll background job progress"}},
        "/api/v1/jobs/{job_id}/retry": {"post": {"summary": "Retry failed or cancelled job"}},
        "/api/v1/jobs/{job_id}/cancel": {"post": {"summary": "Request safe cancellation"}},
        "/api/v1/comparisons": {"post": {"summary": "Compare similarity across user-owned tracks"}},
        "/api/v1/songs/{song_id}/lyrics": {"get": {"summary": "Get transcription revisions & translations"}, "put": {"summary": "Save user transcript edit"}},
        "/api/v1/songs/{song_id}/lyrics/restore": {"post": {"summary": "Restore original machine transcript"}},
        "/api/v1/songs/{song_id}/lyrics/translate": {"post": {"summary": "Translate lyrics across EN/HI/GU"}},
        "/api/v1/preferences": {"get": {"summary": "Get user listening preferences"}, "put": {"summary": "Save listening preferences"}},
        "/api/v1/wellness/library-recommendations": {"get": {"summary": "Rank user's persistent library for context"}},
        "/api/v1/playlists": {"get": {"summary": "List playlists"}, "post": {"summary": "Create playlist"}},
        "/api/v1/playlists/{playlist_id}": {"patch": {"summary": "Update playlist"}, "delete": {"summary": "Delete playlist"}},
        "/api/v1/playlists/{playlist_id}/tracks": {"post": {"summary": "Add owned song to playlist"}},
        "/api/v1/playlists/{playlist_id}/tracks/{song_id}": {"delete": {"summary": "Remove song from playlist"}},
        "/api/v1/reports": {"post": {"summary": "Generate PDF, Excel, JSON, CSV, or Subtitle report"}, "get": {"summary": "List generated reports"}},
        "/api/v1/reports/{report_id}/download": {"get": {"summary": "Download authorized report"}},
        "/api/v1/reports/{report_id}": {"delete": {"summary": "Delete generated report"}},
        "/api/v1/admin/stats": {"get": {"summary": "Admin operational metrics & service health"}},
        "/api/v1/admin/users": {"get": {"summary": "Admin user listing (non-sensitive)"}},
        "/api/v1/admin/users/{user_id}/status": {"patch": {"summary": "Suspend or reactivate account"}},
        "/api/v1/admin/audit-logs": {"get": {"summary": "Sanitized audit events"}},
    }
    return jsonify(
        {
            "openapi": "3.0.3",
            "info": {
                "title": "Audio Pattern Detection Platform API",
                "version": get_config().app_version,
                "description": "Educational music intelligence, source separation, Raag research, multilingual lyrics, and wellness evidence REST API.",
            },
            "components": {
                "securitySchemes": {
                    "BearerAuth": {"type": "http", "scheme": "bearer", "bearerFormat": "JWT"}
                }
            },
            "paths": paths,
        }
    )
