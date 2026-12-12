"""Celery background tasks for audio analysis, batch synchronization, and cooperative cancellation."""

from __future__ import annotations

import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from celery.utils.log import get_task_logger
from sqlalchemy import select

from backend.celery_app import celery_app
from backend.repositories.platform_repo import persist_completed_analysis_run, write_audit_log
from backend.storage_backend import get_private_storage
from backend.worker_subprocess import run_pipeline_isolated
from core.config import get_config
from core.pipeline import AnalysisOptions
from core.schemas import AnalysisReport, AudioMetadata
from database.base import utc_now
from database.models import AnalysisJob, AudioAsset, BatchJob, Song
from database.session import db_session_scope

logger = get_task_logger(__name__)


def _refresh_batch_status(session, batch_id: uuid.UUID) -> None:
    batch = session.get(BatchJob, batch_id)
    if batch is None:
        return
    jobs = list(session.scalars(select(AnalysisJob).where(AnalysisJob.batch_id == batch_id)).all())
    if not jobs:
        return
    statuses = {j.status for j in jobs}
    if statuses & {"queued", "running", "cancellation_requested"}:
        batch.status = "running"
    elif statuses <= {"completed"}:
        batch.status = "completed"
        batch.completed_at = utc_now()
    elif statuses <= {"cancelled"}:
        batch.status = "cancelled"
        batch.completed_at = utc_now()
    elif "failed" in statuses and not (statuses & {"completed", "partially_completed"}):
        batch.status = "failed"
        batch.completed_at = utc_now()
    else:
        batch.status = "partially_completed"
        batch.completed_at = utc_now()


@celery_app.task(bind=True, name="backend.tasks.run_analysis_job", max_retries=2, default_retry_delay=5)
def run_analysis_job_task(self, job_id_str: str) -> dict[str, Any]:
    """Execute audio analysis in background worker passing ONLY database IDs across Redis."""
    job_uuid = uuid.UUID(job_id_str)
    cfg = get_config()
    storage = get_private_storage(cfg)
    t_start = time.perf_counter()

    with db_session_scope() as session:
        job = session.get(AnalysisJob, job_uuid)
        if job is None:
            return {"status": "missing", "job_id": job_id_str}
        # Idempotency guard
        if job.status in {"completed", "partially_completed", "cancelled"}:
            return {"status": job.status, "job_id": job_id_str, "idempotent_skip": True}
        if job.status == "cancellation_requested":
            job.status = "cancelled"
            job.current_stage = "cancelled"
            job.completed_at = utc_now()
            song = session.get(Song, job.song_id)
            if song is not None:
                song.analysis_status = "cancelled"
            if job.batch_id:
                _refresh_batch_status(session, job.batch_id)
            return {"status": "cancelled", "job_id": job_id_str}

        song = session.get(Song, job.song_id)
        asset = session.scalar(
            select(AudioAsset).where(AudioAsset.song_id == job.song_id, AudioAsset.asset_kind == "original")
        )
        if song is None or asset is None:
            job.status = "failed"
            job.error_code = "ASSET_NOT_FOUND"
            job.sanitized_error = "Authorized song file asset could not be located."
            job.completed_at = utc_now()
            return {"status": "failed", "job_id": job_id_str}

        job.status = "running"
        job.current_stage = "loading_audio"
        job.progress_pct = 15
        job.started_at = utc_now()
        job.celery_task_id = self.request.id or job.celery_task_id
        song.analysis_status = "running"
        if job.batch_id:
            _refresh_batch_status(session, job.batch_id)

        owner_id_str = str(job.owner_id)
        storage_key = asset.storage_key
        opts_dict = dict(job.options_snapshot or {})
        meta = AudioMetadata(
            song_id=str(song.song_id),
            title=song.title,
            original_filename=song.original_filename,
            stored_filename=Path(storage_key).name,
            format=song.format,
            mime_type=song.mime_type,
            file_size_bytes=song.file_size_bytes,
            duration_sec=song.duration_sec,
            sample_rate=song.sample_rate,
            channels=song.channels,
            bit_depth=song.bit_depth,
            codec=song.codec,
            decoder_used=song.decoder_used,
            sha256=song.sha256,
            uploaded_at=song.created_at.isoformat(),
            rights_confirmed=song.rights_confirmed,
        )

    local_audio_path = storage.resolve_local_path(owner_id_str, storage_key)
    options = AnalysisOptions(**{k: v for k, v in opts_dict.items() if k in AnalysisOptions.__dataclass_fields__})

    # Re-check cooperative cancellation before heavy DSP/AI compute
    with db_session_scope() as session:
        job = session.get(AnalysisJob, job_uuid)
        if job and job.status == "cancellation_requested":
            job.status = "cancelled"
            job.current_stage = "cancelled"
            job.completed_at = utc_now()
            if job.batch_id:
                _refresh_batch_status(session, job.batch_id)
            return {"status": "cancelled", "job_id": job_id_str}
        if job:
            job.current_stage = "running_analysis_pipeline"
            job.progress_pct = 45

    heavy_requested = bool(
        options.enable_source_separation
        or options.enable_lyrics
        or (options.execution_profile == "local_advanced" and (options.enable_mood or options.enable_genre))
    )
    use_subproc = bool(cfg.worker_isolate_heavy_models and heavy_requested)

    try:
        with tempfile.TemporaryDirectory() as stem_stage_dir:
            report_json, staged_stem_files = run_pipeline_isolated(
                audio_path=local_audio_path,
                metadata=meta,
                options=options,
                stem_staging_dir=Path(stem_stage_dir),
                use_subprocess=use_subproc,
            )
            report = AnalysisReport.model_validate_json(report_json)

            # Move any generated stems securely into user's private storage backend
            stem_storage_keys: dict[str, tuple[str, str, int]] = {}
            for s_name, s_fpath in staged_stem_files.items():
                p = Path(s_fpath)
                if p.exists():
                    s_key, s_sha, s_sz = storage.save_bytes(owner_id_str, "stems", "wav", p.read_bytes())
                    stem_storage_keys[s_name] = (s_key, s_sha, s_sz)
                    if s_name in report.source_separation.stems:
                        report.source_separation.stems[s_name].stored_filename = s_key

        proc_sec = round(time.perf_counter() - t_start, 3)

        with db_session_scope() as session:
            job = session.get(AnalysisJob, job_uuid)
            if job is None:
                return {"status": "missing"}
            if job.status == "cancellation_requested":
                # Clean up saved stems if cancelled mid-flight
                for s_key, _, _ in stem_storage_keys.values():
                    storage.delete_key(owner_id_str, s_key)
                job.status = "cancelled"
                job.current_stage = "cancelled"
                job.completed_at = utc_now()
                if job.batch_id:
                    _refresh_batch_status(session, job.batch_id)
                return {"status": "cancelled", "job_id": job_id_str}

            run = persist_completed_analysis_run(
                session,
                job=job,
                report=report,
                stem_storage_keys=stem_storage_keys,
                processing_duration_sec=proc_sec,
            )
            if job.batch_id:
                _refresh_batch_status(session, job.batch_id)
            write_audit_log(
                session,
                "analysis.complete",
                "analysis_run",
                str(run.run_id),
                actor_user_id=job.owner_id,
                details={"duration_sec": proc_sec, "status": job.status},
            )
            return {"status": job.status, "job_id": job_id_str, "run_id": str(run.run_id)}

    except Exception as exc:
        logger.exception("Analysis job %s failed", job_id_str)
        sanitized = f"{type(exc).__name__}: Analysis processing failed."
        with db_session_scope() as session:
            job = session.get(AnalysisJob, job_uuid)
            if job is not None:
                job.status = "failed"
                job.current_stage = "failed"
                job.error_code = type(exc).__name__[:64]
                job.sanitized_error = sanitized
                job.completed_at = utc_now()
                song = session.get(Song, job.song_id)
                if song is not None:
                    song.analysis_status = "failed"
                if job.batch_id:
                    _refresh_batch_status(session, job.batch_id)
                write_audit_log(
                    session,
                    "analysis.fail",
                    "analysis_job",
                    job_id_str,
                    actor_user_id=job.owner_id,
                    outcome="failed",
                    details={"error_code": type(exc).__name__},
                )
        return {"status": "failed", "job_id": job_id_str, "error": sanitized}
