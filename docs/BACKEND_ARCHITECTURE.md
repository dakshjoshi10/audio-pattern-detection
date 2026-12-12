# Phase 8 Backend Architecture

Audio Pattern Detection separates **Standalone Demonstration Mode** (`APP_MODE=standalone`, session storage, zero DB/Redis requirement) from **Full Platform Mode** (`APP_MODE=full_platform`, Flask REST API + PostgreSQL + Redis + Celery workers + Private Storage).

## 1. Layered Design
- **Frontend (`app.py`, `pages/*.py`, `ui/api_client.py`):** In `full_platform` mode, Streamlit communicates strictly via HTTP `PlatformAPIClient` (`/api/v1/*`) using short-lived Bearer JWTs and refresh rotation, never touching PostgreSQL directly. Fails closed when `/api/v1/ready` is unhealthy.
- **Flask REST API (`backend/app.py`, `backend/routes/*.py`, `backend/middleware/`, `backend/security/`):** Application factory registering `/api/v1/` blueprints (`health`, `auth`, `songs`, `analysis`, `lyrics`, `playlists`, `reports`, `admin`), OpenAPI 3.0.3 spec (`/api/v1/openapi.json`), and sanitized error envelopes.
- **Repositories (`backend/repositories/platform_repo.py`):** SQLAlchemy 2.0 ORM queries enforcing `owner_id == current_user_id` on every track, job, transcript, playlist, preference, and report.
- **Background Workers (`backend/celery_app.py`, `backend/tasks.py`, `backend/worker_subprocess.py`):** Celery (`concurrency=1`, `worker_prefetch_multiplier=1`, `worker_max_tasks_per_child=12`) receives only database IDs over Redis and delegates heavy neural AI runs to isolated child processes so PyTorch/CTranslate2 allocations exit cleanly.
- **Shared Core Engines (`core/`, `engines/`, `reports/`):** Reused without duplication across both modes.
