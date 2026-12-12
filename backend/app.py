"""Flask REST API application factory for Phase 8 Full-Platform mode."""

from __future__ import annotations

import os

from flask import Flask, jsonify

from backend.config import validate_backend_runtime
from backend.errors import register_error_handlers
from backend.extensions import init_extensions
from backend.routes.admin import admin_bp
from backend.routes.analysis import analysis_bp
from backend.routes.auth import auth_bp
from backend.routes.health import health_bp
from backend.routes.lyrics import lyrics_bp
from backend.routes.playlists import playlists_bp
from backend.routes.reports import reports_bp
from backend.routes.songs import songs_bp
from core.config import get_config


def create_flask_app() -> Flask:
    """Create and configure the modular Flask REST API application."""
    cfg = validate_backend_runtime(get_config())

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = max(cfg.max_upload_size_bytes * max(cfg.max_batch_files, 2), 64 * 1024 * 1024)
    app.config["JSON_SORT_KEYS"] = False

    init_extensions(app, cfg)
    register_error_handlers(app)

    app.register_blueprint(health_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(songs_bp)
    app.register_blueprint(analysis_bp)
    app.register_blueprint(lyrics_bp)
    app.register_blueprint(playlists_bp)
    app.register_blueprint(reports_bp)
    app.register_blueprint(admin_bp)

    @app.get("/api/health")
    def legacy_health():
        return jsonify({"status": "ok", "service": "audio-pattern-detection-api", "version": cfg.app_version})

    return app


if __name__ == "__main__":
    application = create_flask_app()
    port = int(os.getenv("FLASK_PORT", str(get_config().flask_port)))
    application.run(host="127.0.0.1", port=port, debug=False)
