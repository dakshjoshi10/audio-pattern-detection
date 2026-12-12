"""Shared Flask extensions initialization."""

from __future__ import annotations

from flask import Flask
from flask_cors import CORS

from core.config import AppConfig


def init_extensions(app: Flask, cfg: AppConfig) -> None:
    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]
    CORS(
        app,
        resources={r"/api/*": {"origins": origins or ["http://localhost:8501"]}},
        supports_credentials=False,
    )
