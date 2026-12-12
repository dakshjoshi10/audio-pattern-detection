# Platform Administration & Monitoring

Implemented in [backend/routes/admin.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/backend/routes/admin.py) and [pages/admin_panel.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/pages/admin_panel.py).

## Security Boundaries
- Guarded strictly by `@require_role("admin")`. Public `/api/v1/auth/register` always creates `standard_user` accounts.
- Admin accounts are provisioned explicitly via `python -m database.seed --admin-email <email>` (password supplied via terminal prompt or environment variable, zero hardcoded passwords).
- **Non-Sensitive Scope:** Administrators can inspect aggregate counts (`users`, `songs`, `storage_bytes`, queue statuses), service health (PostgreSQL, Redis, Celery worker ping), non-sensitive `audit_logs`, and suspend/reactivate accounts (cannot suspend themselves). Administrators **cannot** access user passwords, JWTs, raw private audio, private lyrics, or private generated reports.
