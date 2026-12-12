# Security Architecture & Privacy Controls

1. **IDOR & Ownership Isolation:** Every query against `songs`, `audio_assets`, `analysis_jobs`, `analysis_runs`, `transcriptions`, `playlists`, and `generated_reports` scopes by `owner_id == g.current_user_id`. Cross-user requests return `404` without confirming whether another user owns an ID or SHA-256 recording hash.
2. **Role-Based Access Control:** Public registration forces `role="standard_user"`. `@require_role("admin")` enforces admin operational views while withholding raw private lyrics, audio downloads, passwords, and tokens.
3. **File & Path Safety:** Validates file size, rights confirmation, magic bytes, real decoding, duration, and per-user storage quota. `LocalPrivateStorage` confines keys to `<root>/users/<user_id>/<category>/<random>.<ext>` using `Path.resolve().is_relative_to(...)` traversal checks and omits OS paths from API JSON/reports.
4. **Injection Prevention:** Parameterized SQLAlchemy ORM queries (SQL injection defense); HTML escaping in WeasyPrint templates; spreadsheet formula-prefix neutralization (`'=` etc.) across both CSV and Excel workbooks (`_sanitize_csv_cell`).
5. **Audit Log Redaction:** `redact_sensitive()` recursively replaces `password`, `token`, `secret`, `jwt`, and `authorization` keys with `[REDACTED]` before persisting `audit_logs`.
