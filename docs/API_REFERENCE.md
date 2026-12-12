# Versioned REST API Reference (`/api/v1/`)

Live OpenAPI 3.0.3 schema served at `GET /api/v1/openapi.json` (Flask port `5001`).

## Endpoints Overview
- **Health & Catalog:** `GET /api/v1/health`, `GET /api/v1/ready`, `GET /api/v1/openapi.json`, `GET /api/v1/settings/languages`, `GET /api/v1/wellness/catalog`
- **Authentication (`/api/v1/auth`):** `POST /register`, `POST /login`, `POST /refresh`, `POST /logout`, `GET /me`, `PATCH /me`, `DELETE /me`, `POST /change-password` (`POST /request-password-reset` & `/verify-email` return `501 Not Configured` cleanly)
- **Songs (`/api/v1/songs`):** `POST ""`, `GET ""` (`?q=&format=&tag=&sort_by=&limit=&offset=`), `GET /<song_id>`, `PATCH /<song_id>`, `GET /<song_id>/audio`, `DELETE /<song_id>`
- **Analysis, Jobs & Batches (`/api/v1`):** `POST /songs/<song_id>/analyze`, `POST /batch-analyze`, `GET /batches/<batch_id>`, `GET /jobs`, `GET /jobs/<job_id>`, `POST /jobs/<job_id>/cancel`, `POST /jobs/<job_id>/retry`, `GET /songs/<song_id>/analyses`, `GET /songs/<song_id>/analysis`, `POST /comparisons`
- **Lyrics & Translation:** `GET /songs/<song_id>/lyrics`, `PUT /songs/<song_id>/lyrics`, `POST /songs/<song_id>/lyrics/restore`, `POST /songs/<song_id>/lyrics/translate`
- **Playlists, Preferences & Wellness:** `GET/PUT /preferences`, `GET /wellness/library-recommendations`, `GET/POST /playlists`, `PATCH/DELETE /playlists/<playlist_id>`, `POST/DELETE /playlists/<playlist_id>/tracks`
- **Reports (`/api/v1/reports`):** `POST ""` (`pdf`, `xlsx`, `batch_xlsx`, `json`, `csv`, `txt`, `srt`, `vtt`, `lrc`), `GET ""`, `GET /<report_id>/download`, `DELETE /<report_id>`
- **Administration (`/api/v1/admin`, Admin RBAC only):** `GET /stats`, `GET /users`, `PATCH /users/<user_id>/status`, `GET /jobs`, `GET /audit-logs`
