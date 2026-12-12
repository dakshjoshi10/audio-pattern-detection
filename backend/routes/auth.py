"""Authentication, session rotation, password management, and account deletion endpoints."""

from __future__ import annotations

from flask import Blueprint, g, jsonify, request

from backend.middleware.auth_middleware import client_ip_prefix, require_auth
from backend.repositories.platform_repo import (
    authenticate_with_password,
    change_user_password,
    get_user_storage_usage_bytes,
    register_standard_user,
    revoke_session_by_id,
    rotate_refresh_token,
    write_audit_log,
)
from backend.security.auth import AuthenticationError, LoginRateLimiter, verify_password
from backend.storage_backend import get_private_storage
from database.models import User
from database.session import db_session_scope

auth_bp = Blueprint("auth_v1", __name__, url_prefix="/api/v1/auth")


def _serialize_user(user: User, storage_used: int = 0) -> dict:
    return {
        "user_id": str(user.user_id),
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "is_active": user.is_active,
        "preferred_ui_language": user.preferred_ui_language,
        "storage_quota_bytes": user.storage_quota_bytes,
        "storage_used_bytes": storage_used,
        "created_at": user.created_at.isoformat(),
    }


@auth_bp.post("/register")
def register():
    body = request.get_json(silent=True) or {}
    email = str(body.get("email") or "")
    password = str(body.get("password") or "")
    full_name = str(body.get("full_name") or "")
    lang = str(body.get("preferred_ui_language") or "en")

    # Never honor client-supplied role privilege escalation
    try:
        with db_session_scope() as session:
            user = register_standard_user(session, email=email, password=password, full_name=full_name, preferred_ui_language=lang)
            return jsonify({"user": _serialize_user(user, 0)}), 201
    except ValueError as exc:
        code = 409 if "already exists" in str(exc).lower() else 400
        return jsonify({"error": "registration_rejected", "message": str(exc)}), code


@auth_bp.post("/login")
def login():
    body = request.get_json(silent=True) or {}
    email = str(body.get("email") or "").strip().lower()
    password = str(body.get("password") or "")
    if not email or not password:
        return jsonify({"error": "bad_request", "message": "Email and password are required."}), 400

    ip_pref = client_ip_prefix()
    limiter = LoginRateLimiter()
    try:
        allowed, _remaining = limiter.check_and_record_attempt(email, ip_pref)
    except AuthenticationError as exc:
        return jsonify({"error": "service_unavailable", "message": str(exc)}), 503

    if not allowed:
        return jsonify({"error": "rate_limited", "message": "Too many failed login attempts. Please wait before retrying."}), 429

    try:
        with db_session_scope() as session:
            user, tokens = authenticate_with_password(session, email=email, password=password, ip_prefix=ip_pref)
            used = get_user_storage_usage_bytes(session, user.user_id)
            limiter.reset_failures(email, ip_pref)
            return jsonify({"user": _serialize_user(user, used), **tokens}), 200
    except AuthenticationError as exc:
        limiter.record_failure(email, ip_pref)
        return jsonify({"error": "unauthorized", "message": str(exc)}), 401


@auth_bp.post("/refresh")
def refresh():
    body = request.get_json(silent=True) or {}
    raw_refresh = str(body.get("refresh_token") or "")
    ip_pref = client_ip_prefix()
    try:
        with db_session_scope() as session:
            user, tokens = rotate_refresh_token(session, raw_refresh, ip_prefix=ip_pref)
            used = get_user_storage_usage_bytes(session, user.user_id)
            return jsonify({"user": _serialize_user(user, used), **tokens}), 200
    except AuthenticationError as exc:
        return jsonify({"error": "unauthorized", "message": str(exc)}), 401


@auth_bp.post("/logout")
@require_auth
def logout():
    LoginRateLimiter().revoke_access_jti(g.current_token_jti)
    with db_session_scope() as session:
        revoke_session_by_id(session, g.current_session_id, g.current_user_id)
    return jsonify({"status": "logged_out"}), 200


@auth_bp.get("/me")
@require_auth
def get_me():
    with db_session_scope() as session:
        user = session.get(User, g.current_user_id)
        if user is None:
            return jsonify({"error": "not_found", "message": "User not found."}), 404
        used = get_user_storage_usage_bytes(session, user.user_id)
        return jsonify({"user": _serialize_user(user, used)}), 200


@auth_bp.patch("/me")
@require_auth
def update_me():
    body = request.get_json(silent=True) or {}
    with db_session_scope() as session:
        user = session.get(User, g.current_user_id)
        if user is None:
            return jsonify({"error": "not_found", "message": "User not found."}), 404
        if "full_name" in body and isinstance(body["full_name"], str):
            user.full_name = body["full_name"].strip()[:120]
        if "preferred_ui_language" in body and body["preferred_ui_language"] in {"en", "hi", "gu"}:
            user.preferred_ui_language = body["preferred_ui_language"]
        used = get_user_storage_usage_bytes(session, user.user_id)
        return jsonify({"user": _serialize_user(user, used)}), 200


@auth_bp.post("/change-password")
@require_auth
def change_password():
    body = request.get_json(silent=True) or {}
    cur_pw = str(body.get("current_password") or "")
    new_pw = str(body.get("new_password") or "")
    try:
        with db_session_scope() as session:
            change_user_password(session, g.current_user_id, cur_pw, new_pw)
        LoginRateLimiter().revoke_access_jti(g.current_token_jti)
        return jsonify({"status": "password_updated", "note": "All active sessions revoked; please sign in again."}), 200
    except (ValueError, AuthenticationError) as exc:
        code = 401 if isinstance(exc, AuthenticationError) else 400
        return jsonify({"error": "password_change_failed", "message": str(exc)}), code


@auth_bp.delete("/me")
@require_auth
def delete_my_account():
    body = request.get_json(silent=True) or {}
    confirm_pw = str(body.get("password") or "")
    if not confirm_pw:
        return jsonify({"error": "bad_request", "message": "Password confirmation is required to delete your account."}), 400

    uid = g.current_user_id
    with db_session_scope() as session:
        user = session.get(User, uid)
        if user is None:
            return jsonify({"error": "not_found", "message": "Account not found."}), 404
        ok, _ = verify_password(confirm_pw, user.password_hash)
        if not ok:
            return jsonify({"error": "unauthorized", "message": "Incorrect confirmation password."}), 401
        write_audit_log(session, "user.delete", "user", str(uid), actor_user_id=None, details={"self_deleted": True})
        session.delete(user)

    deleted_files = get_private_storage().delete_user_tree(str(uid))
    LoginRateLimiter().revoke_access_jti(g.current_token_jti)
    return jsonify({"status": "account_deleted", "deleted_files": deleted_files}), 200


@auth_bp.post("/request-password-reset")
@auth_bp.post("/verify-email")
def unconfigured_email_flows():
    """Never emit fake password-reset or email-verification links when SMTP is not configured."""
    return (
        jsonify(
            {
                "error": "not_configured",
                "message": "Email delivery / SMTP is not configured in this deployment. Password recovery emails are disabled.",
            }
        ),
        501,
    )
