# PostgreSQL Database Schema & Migrations

Managed via **SQLAlchemy 2.0** ([database/models.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/database/models.py)) and **Alembic** ([alembic.ini](file:///Users/dakshjoshi/Desktop/PROJECT-2/alembic.ini), [0001_phase8_initial](file:///Users/dakshjoshi/Desktop/PROJECT-2/database/migrations/versions/0001_phase8_initial_phase8_initial_schema.py)).

## 1. Normalized Tables (23 Entities)
| Domain | Tables |
| --- | --- |
| Auth & RBAC | `users`, `roles`, `user_roles`, `auth_sessions` |
| Audio Library & Storage | `songs`, `audio_assets`, `vocal_stems` (no binary audio blobs stored in PostgreSQL) |
| Background Jobs & Batches | `batch_jobs`, `analysis_jobs` |
| Versioned Analysis & Provenance | `analysis_runs`, `module_analysis_results`, `model_provenance` |
| Indian Classical Intelligence | `raag_candidates`, `raag_segments` |
| Lyrics Revisions & MT | `transcriptions`, `transcription_revisions`, `translation_results` |
| Wellness, Preferences & Playlists | `wellness_analysis_results`, `listening_preferences`, `playlists`, `playlist_items` |
| Reports & Auditing | `generated_reports`, `audit_logs` |

## 2. Migration & Seeding Commands
```bash
source .venv/bin/activate
alembic upgrade head
python -m database.seed --seed-only
# Optional password-prompted admin bootstrap (zero hardcoded passwords):
python -m database.seed --admin-email admin@example.com
```
- **Rollback Verification:** Tested `alembic upgrade head` -> `downgrade base` -> `upgrade head` cleanly on isolated `audio_pattern_detection_test` PostgreSQL DB.
