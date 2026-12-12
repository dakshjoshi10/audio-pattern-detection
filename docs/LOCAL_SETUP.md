# Local macOS / Linux Setup & Startup Guide (Phase 1–8)

## 1. Execution Modes
- **Standalone Demonstration (`APP_MODE=standalone`):** Session-only storage, no PostgreSQL/Redis required.
- **Full Platform (`APP_MODE=full_platform`):** Flask REST API (`127.0.0.1:5001`), PostgreSQL (`127.0.0.1:5432`), Redis (`127.0.0.1:6379`), Celery Worker (`concurrency=1`), and Streamlit UI (`http://localhost:8501`).

## 2. Database & Migrations (First-Time)
```bash
source .venv/bin/activate
alembic upgrade head
python -m database.seed --seed-only
# Optional admin bootstrap:
python -m database.seed --admin-email admin@example.com
```

## 3. Startup Commands (`full_platform` Mode)
```bash
# 1. Start Redis (macOS Homebrew)
brew services start redis

# 2. Start Celery Worker (conservative 1-task concurrency)
source .venv/bin/activate
APP_MODE=full_platform .venv/bin/celery -A backend.celery_app.celery_app worker --loglevel=info --concurrency=1

# 3. Start Flask REST API (port 5001)
APP_MODE=full_platform .venv/bin/python -m backend.app

# 4. Start Streamlit Frontend (port 8501)
APP_MODE=full_platform .venv/bin/streamlit run app.py --server.port 8501 --server.address localhost
```

## 4. Shutdown Commands
Stop Streamlit, Flask, and Celery via `Ctrl+C` (or cancel background tasks), and stop Redis if desired with `brew services stop redis`.
