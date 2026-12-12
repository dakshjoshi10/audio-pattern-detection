# Authentication & Session Security

Implemented in [backend/security/auth.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/backend/security/auth.py) and [backend/middleware/auth_middleware.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/backend/middleware/auth_middleware.py).

1. **Password Hashing:** `Argon2id` (`time_cost=3`, `memory_cost=65536` KiB, `parallelism=2`) via `argon2-cffi`, never storing or logging plaintext passwords.
2. **JWT Access + Refresh Token Rotation:**
   - Short-lived `HS256` access tokens (`ACCESS_TOKEN_TTL_SEC=900`), validated on `exp`, `iat`, `jti`, `sub`, `sid`, and `typ="access"`.
   - High-entropy opaque refresh tokens stored strictly as SHA-256 hashes inside `auth_sessions` with `token_family_id` rotation. Reuse of any rotated refresh token immediately revokes the entire token family.
   - Logout and password changes revoke active DB sessions and register access `jti` identifiers in Redis.
   - Tokens in URL query parameters (`?token=...`) are explicitly rejected (`400 Bad Request`).
3. **Brute-Force Rate Limiting:** Sliding-window login limiter backed by Redis (`LOGIN_RATE_LIMIT_MAX=8` per `300 s`), returning HTTP `429`.
4. **Placeholder Secret Rejection:** Refuses default secrets (`change-this-in-production`) or secrets `< 24` chars in `full_platform` mode.
5. **Unconfigured Email Handling:** Password reset and email verification endpoints honestly return HTTP `501` rather than fabricating email delivery.
