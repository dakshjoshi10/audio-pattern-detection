"""Celery application configured with conservative worker concurrency and Redis broker/backend."""

from __future__ import annotations

from celery import Celery

from core.config import get_config


def make_celery() -> Celery:
    cfg = get_config()
    app = Celery(
        "audio_pattern_detection",
        broker=cfg.celery_broker_url,
        backend=cfg.celery_result_backend,
        include=["backend.tasks"],
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        worker_concurrency=1,
        worker_prefetch_multiplier=1,
        task_acks_late=True,
        worker_max_tasks_per_child=12,
        task_track_started=True,
        broker_connection_retry_on_startup=True,
    )
    return app


celery_app = make_celery()
