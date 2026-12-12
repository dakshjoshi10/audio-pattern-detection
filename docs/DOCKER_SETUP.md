# Docker & Development Orchestration Guide

Files provided: [docker-compose.yml](file:///Users/dakshjoshi/Desktop/PROJECT-2/docker-compose.yml), [docker/Dockerfile.backend](file:///Users/dakshjoshi/Desktop/PROJECT-2/docker/Dockerfile.backend), and [docker/Dockerfile.frontend](file:///Users/dakshjoshi/Desktop/PROJECT-2/docker/Dockerfile.frontend).

## Architecture & Security Design
- Runs `postgres:16-alpine`, `redis:7-alpine`, `flask_api` (non-root user `apduser`, port `127.0.0.1:5001`), `celery_worker` (`--concurrency=1`), and `streamlit_ui` (non-root user `apdui`, port `127.0.0.1:8501`).
- Binds every host port strictly to `127.0.0.1` so internal database/broker services are not exposed publicly.
- Installs Linux CPU-only PyTorch wheels alongside `ffmpeg`, `libsndfile1`, Pango/HarfBuzz/Cairo libraries, and `fonts-noto-core`, without baking large model weights into images (`apd_model_cache` persistent volume).
- **Verification Note:** Docker daemon is stopped in the current local macOS host environment (`DOCKER_DAEMON_STOPPED`), so container builds remain verified by inspection and Linux packaging alignment rather than live Docker daemon execution.
