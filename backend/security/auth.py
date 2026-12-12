"""Argon2id password hashing, JWT access tokens, refresh token rotation, and Redis rate limiting."""

from __future__ import annotations

import hashlib
import secrets
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import jwt
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerifyMismatchError

from core.config import get_config

_PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)

_PLACEHOLDER_SECRETS = {
    "",
    "change-this-in-production",
    "change-this-jwt-secret-in-production",
}

_SENSITIVE_KEYS = {
    "password",
    "password_hash",
    "token",
    "access_token",
    "refresh_token",
    "authorization",
    "jwt",
    "secret",
    "secret_key",
}


class AuthenticationError(RuntimeError):
    """Raised when credentials, secrets, or tokens are missing/invalid/expired."""


def hash_password(password: str) -> str:
    """Hash a password using Argon2id."""
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    return _PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> tuple[bool, bool]:
    """Verify password against Argon2id hash; returns (is_valid, needs_rehash)."""
    try:
        ok = _PASSWORD_HASHER.verify(password_hash, password)
        return bool(ok), _PASSWORD_HASHER.check_needs_rehash(password_hash)
    except (VerifyMismatchError, InvalidHashError):
        return False, False


def _get_signing_secret() -> str:
    cfg = get_config()
    sec = (cfg.jwt_secret_key or cfg.secret_key or "").strip()
    if sec in _PLACEHOLDER_SECRETS or len(sec) < 24:
        raise AuthenticationError(
            "A secure non-placeholder JWT_SECRET_KEY / SECRET_KEY (>=24 chars) is required in full_platform mode."
        )
    return sec


def sha256_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def issue_access_token(
    user_id: str,
    role: str,
    session_id: str,
    ttl_sec: Optional[int] = None,
) -> tuple[str, str, int]:
    """Issue a signed HS256 JWT access token returning (token, jti, expires_in_sec)."""
    cfg = get_config()
    ttl = int(ttl_sec if ttl_sec is not None else cfg.access_token_ttl_sec)
    now = datetime.now(timezone.utc)
    jti = uuid.uuid4().hex
    payload = {
        "sub": str(user_id),
        "role": str(role),
        "sid": str(session_id),
        "jti": jti,
        "typ": "access",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=ttl)).timestamp()),
    }
    token = jwt.encode(payload, _get_signing_secret(), algorithm="HS256")
    return token, jti, ttl


def decode_access_token(token: str) -> dict[str, Any]:
    """Validate HS256 signature, expiration, and required claims."""
    if not token:
        raise AuthenticationError("Missing bearer token.")
    try:
        payload = jwt.decode(
            token,
            _get_signing_secret(),
            algorithms=["HS256"],
            options={"require": ["sub", "role", "sid", "jti", "typ", "exp", "iat"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Access token has expired.") from exc
    except jwt.PyJWTError as exc:
        raise AuthenticationError("Invalid access token.") from exc

    if payload.get("typ") != "access":
        raise AuthenticationError("Invalid token type.")
    return payload


def generate_refresh_token() -> str:
    """Create a high-entropy opaque refresh token."""
    return secrets.token_urlsafe(48)


def redact_sensitive(data: Any) -> Any:
    """Recursively mask sensitive keys before writing audit logs or error telemetry."""
    if isinstance(data, dict):
        return {
            k: ("[REDACTED]" if str(k).lower() in _SENSITIVE_KEYS else redact_sensitive(v))
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [redact_sensitive(x) for x in data]
    return data


class LoginRateLimiter:
    """Sliding-window login throttle backed by Redis (fails safe cleanly if unreachable)."""

    def __init__(self, redis_url: Optional[str] = None) -> None:
        self._redis_url = redis_url or get_config().redis_url
        self._client = None

    def _get_redis(self):
        if self._client is None:
            import redis

            self._client = redis.Redis.from_url(self._redis_url, decode_responses=True, socket_connect_timeout=2)
        return self._client

    def _key(self, email: str, ip_prefix: str) -> str:
        ident = hashlib.sha256(f"{email.lower()}|{ip_prefix}".encode("utf-8")).hexdigest()[:24]
        return f"apd:ratelimit:login:{ident}"

    def check_and_record_attempt(self, email: str, ip_prefix: str) -> tuple[bool, int]:
        """Check whether attempt is allowed; increments failure bucket window."""
        cfg = get_config()
        max_attempts = max(1, int(cfg.login_rate_limit_max))
        window = max(10, int(cfg.login_rate_limit_window_sec))
        key = self._key(email, ip_prefix)
        try:
            r = self._get_redis()
            now_ts = time.time()
            pipe = r.pipeline()
            pipe.zremrangebyscore(key, 0, now_ts - window)
            pipe.zcard(key)
            _, count = pipe.execute()
            if int(count) >= max_attempts:
                return False, 0
            return True, max_attempts - int(count)
        except Exception:
            # Do not fail silently into unrestricted mode if Redis is down, or raise explicit infra error cleanly
            raise AuthenticationError("Authentication rate-limit service (Redis) unavailable.")

    def record_failure(self, email: str, ip_prefix: str) -> None:
        cfg = get_config()
        window = max(10, int(cfg.login_rate_limit_window_sec))
        key = self._key(email, ip_prefix)
        try:
            r = self._get_redis()
            now_ts = time.time()
            pipe = r.pipeline()
            pipe.zadd(key, {f"{now_ts}:{secrets.token_hex(4)}": now_ts})
            pipe.expire(key, window)
            pipe.execute()
        except Exception:
            pass

    def reset_failures(self, email: str, ip_prefix: str) -> None:
        key = self._key(email, ip_prefix)
        try:
            self._get_redis().delete(key)
        except Exception:
            pass

    def revoke_access_jti(self, jti: str, ttl_sec: int = 900) -> None:
        try:
            self._get_redis().setex(f"apd:revoked_jti:{jti}", max(60, int(ttl_sec)), "1")
        except Exception:
            pass

    def is_jti_revoked(self, jti: str) -> bool:
        try:
            return bool(self._get_redis().exists(f"apd:revoked_jti:{jti}"))
        except Exception:
            return False
