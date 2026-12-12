"""Administrator operational monitoring, account status controls, and non-sensitive audit endpoints.

Strictly enforces @require_role("admin") and NEVER exposes user passwords, JWTs,
private song files, transcripts, or report payloads.
"""

from __future__ import annotations

import uuid

from flask import Blueprint, g, jsonify, request
from sqlalchemy import desc, select

from backend.celery_app import celery_app
from backend.middleware.auth_middleware import require_role
from backend.repositories.platform_repo import get_admin_operational_stats, write_audit_log
from core.config import get_config
from database.models import AnalysisJob, AuditLog, AuthSession, User
from database.base import utc_now
from database.session import check_database_health, db_session_scope
from models.registry import MODEL_REGISTRY_CATALOG

admin_bp = Blueprint("admin_v1", __name__, url_prefix="/api/v1/admin")


@admin_bp.get("/stats")
@require_role("admin")
def admin_stats():
    cfg = get_config()
    db_ok, _ = check_database_health()
    redis_ok = False
    try:
        import redis

        redis_ok = bool(redis.Redis.from_url(cfg.redis_url, socket_connect_timeout=1).ping())
    except Exception:
        redis_ok = False

    workers_online = 0
    try:
        ping_res = celery_app.control.inspect(timeout=0.8).ping() or {}
        workers_online = len(ping_res)
    except Exception:
        workers_online = 0

    with db_session_scope() as session:
        stats = get_admin_operational_stats(session)

    return (
        jsonify(
            {
                "metrics": stats,
                "infrastructure": {
                    "database_ok": db_ok,
                    "redis_ok": redis_ok,
                    "celery_workers_online": workers_online,
                    "app_mode": cfg.app_mode,
                    "execution_profile": cfg.execution_profile,
                },
                "models": [
                    {"module": m.module_name, "phase": m.target_phase, "status": m.status, "model_id": m.model_id}
                    for m in MODEL_REGISTRY_CATALOG
                ],
            }
        ),
        200,
    )


@admin_bp.get("/users")
@require_role("admin")
def admin_list_users():
    with db_session_scope() as session:
        users = list(session.scalars(select(User).order_by(desc(User.created_at)).limit(200)).all())
        return (
            jsonify(
                {
                    "users": [
                        {
                            "user_id": str(u.user_id),
                            "email": u.email,
                            "full_name": u.full_name,
                            "role": u.role,
                            "is_active": u.is_active,
                            "preferred_ui_language": u.preferred_ui_language,
                            "created_at": u.created_at.isoformat(),
                            "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None,
                        }
                        for u in users
                    ]
                }
            ),
            200,
        )


@admin_bp.patch("/users/<uuid:user_id>/status")
@require_role("admin")
def admin_toggle_user_status(user_id: uuid.UUID):
    body = request.get_json(silent=True) or {}
    if "is_active" not in body or not isinstance(body["is_active"], bool):
        return jsonify({"error": "bad_request", "message": "Boolean field 'is_active' is required."}), 400

    if user_id == g.current_user_id and not body["is_active"]:
        return jsonify({"error": "bad_request", "message": "Administrators cannot suspend their own account."}), 400

    with db_session_scope() as session:
        target = session.get(User, user_id)
        if target is None:
            return jsonify({"error": "not_found", "message": "User not found."}), 404
        target.is_active = body["is_active"]
        if not target.is_active:
            now = utc_now()
            for sess in session.scalars(select(AuthSession).where(AuthSession.user_id == user_id, AuthSession.revoked_at.is_(None))).all():
                sess.revoked_at = now
        write_audit_log(
            session,
            "admin.user_status_update",
            "user",
            str(user_id),
            actor_user_id=g.current_user_id,
            details={"is_active": target.is_active},
        )
        return jsonify({"user_id": str(target.user_id), "is_active": target.is_active}), 200


@admin_bp.get("/jobs")
@require_role("admin")
def admin_list_jobs():
    with db_session_scope() as session:
        jobs = list(session.scalars(select(AnalysisJob).order_by(desc(AnalysisJob.created_at)).limit(100)).all())
        return (
            jsonify(
                {
                    "jobs": [
                        {
                            "job_id": str(j.job_id),
                            "owner_id": str(j.owner_id),
                            "status": j.status,
                            "current_stage": j.current_stage,
                            "progress_pct": j.progress_pct,
                            "execution_profile": j.execution_profile,
                            "error_code": j.error_code,
                            "created_at": j.created_at.isoformat(),
                        }
                        for j in jobs
                    ]
                }
            ),
            200,
        )


@admin_bp.get("/audit-logs")
@require_role("admin")
def admin_audit_logs():
    with db_session_scope() as session:
        logs = list(session.scalars(select(AuditLog).order_by(desc(AuditLog.created_at)).limit(150)).all())
        return (
            jsonify(
                {
                    "audit_logs": [
                        {
                            "log_id": str(l.log_id),
                            "actor_user_id": str(l.actor_user_id) if l.actor_user_id else None,
                            "action": l.action,
                            "resource_type": l.resource_type,
                            "resource_id": l.resource_id,
                            "outcome": l.outcome,
                            "details": l.details,
                            "created_at": l.created_at.isoformat(),
                        }
                        for l in logs
                    ]
                }
            ),
            200,
        )
