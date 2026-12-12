"""Flask authorization decorators enforcing JWT validation, session state, and RBAC."""

from __future__ import annotations

import uuid
from functools import wraps
from typing import Callable

from flask import g, jsonify, request

from backend.security.auth import AuthenticationError, LoginRateLimiter, decode_access_token
from database.models import AuthSession, User
from database.session import db_session_scope


def client_ip_prefix() -> str:
    raw = (request.remote_addr or "127.0.0.1").strip()
    if "." in raw:
        parts = raw.split(".")
        return ".".join(parts[:3]) + ".0" if len(parts) == 4 else raw
    return raw[:24]


def require_auth(fn: Callable) -> Callable:
    """Validate Bearer JWT, reject URL query-param tokens, verify DB session + active status."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if any(k in request.args for k in ("token", "access_token", "jwt", "auth")):
            return jsonify({"error": "security_violation", "message": "Tokens must never be passed in URL query parameters."}), 400

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return jsonify({"error": "unauthorized", "message": "Missing or malformed Authorization Bearer token."}), 401

        raw_token = auth_header[7:].strip()
        try:
            claims = decode_access_token(raw_token)
        except AuthenticationError as exc:
            return jsonify({"error": "unauthorized", "message": str(exc)}), 401

        if LoginRateLimiter().is_jti_revoked(claims["jti"]):
            return jsonify({"error": "unauthorized", "message": "Token has been revoked."}), 401

        try:
            uid = uuid.UUID(str(claims["sub"]))
            sid = uuid.UUID(str(claims["sid"]))
        except ValueError:
            return jsonify({"error": "unauthorized", "message": "Malformed subject/session identifier."}), 401

        with db_session_scope() as session:
            auth_sess = session.get(AuthSession, sid)
            if auth_sess is None or auth_sess.revoked_at is not None:
                return jsonify({"error": "unauthorized", "message": "Session has been revoked."}), 401
            user = session.get(User, uid)
            if user is None or not user.is_active:
                return jsonify({"error": "forbidden", "message": "Account is suspended or deleted."}), 403
            g.current_user_id = user.user_id
            g.current_user_email = user.email
            g.current_user_role = user.role
            g.current_session_id = auth_sess.session_id
            g.current_token_jti = claims["jti"]

        return fn(*args, **kwargs)

    return wrapper


def require_role(*allowed_roles: str) -> Callable:
    """Enforce backend RBAC role restrictions on top of @require_auth."""

    def decorator(fn: Callable) -> Callable:
        @require_auth
        @wraps(fn)
        def wrapper(*args, **kwargs):
            role = getattr(g, "current_user_role", "standard_user")
            if role not in allowed_roles:
                return jsonify({"error": "forbidden", "message": "Insufficient privileges for this operation."}), 403
            return fn(*args, **kwargs)

        return wrapper

    return decorator
