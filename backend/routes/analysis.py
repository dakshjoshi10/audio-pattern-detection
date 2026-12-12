"""Background analysis submission, batch queuing, job polling, retry/cancel, history & comparisons."""

from __future__ import annotations

import uuid
from typing import Any

from flask import Blueprint, g, jsonify, request
from sqlalchemy import desc, select

from backend.middleware.auth_middleware import require_auth
from backend.repositories.platform_repo import (
    create_analysis_job_record,
    get_owned_song,
    write_audit_log,
)
from backend.routes.songs import ingest_authorized_upload_for_user
from backend.tasks import run_analysis_job_task
from core.audio_loader import AudioDecodingError, AudioValidationError
from core.config import get_config
from core.schemas import AnalysisReport
from database.base import utc_now
from database.models import AnalysisJob, AnalysisRun, BatchJob, User
from database.session import db_session_scope
from engines.similarity_engine import compute_similarity_matrix

analysis_bp = Blueprint("analysis_v1", __name__, url_prefix="/api/v1")


def _serialize_job(job: AnalysisJob) -> dict[str, Any]:
    return {
        "job_id": str(job.job_id),
        "song_id": str(job.song_id),
        "batch_id": str(job.batch_id) if job.batch_id else None,
        "celery_task_id": job.celery_task_id,
        "execution_profile": job.execution_profile,
        "status": job.status,
        "current_stage": job.current_stage,
        "progress_pct": job.progress_pct,
        "requested_modules": job.requested_modules,
        "error_code": job.error_code,
        "sanitized_error": job.sanitized_error,
        "retry_count": job.retry_count,
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


def _parse_options_dict(raw: dict[str, Any]) -> dict[str, Any]:
    cfg = get_config()
    prof = str(raw.get("execution_profile") or cfg.execution_profile)
    if prof not in {"cloud_lightweight", "local_advanced"}:
        prof = "cloud_lightweight"
    return {
        "execution_profile": prof,
        "enable_mood": bool(raw.get("enable_mood", True)),
        "enable_genre": bool(raw.get("enable_genre", True)),
        "enable_instruments": bool(raw.get("enable_instruments", True)),
        "enable_embeddings": bool(raw.get("enable_embeddings", True)),
        "enable_recommendations": bool(raw.get("enable_recommendations", True)),
        "enable_source_separation": bool(raw.get("enable_source_separation", False)),
        "enable_vocal_analysis": bool(raw.get("enable_vocal_analysis", True)),
        "enable_autotune_evidence": bool(raw.get("enable_autotune_evidence", raw.get("enable_autotune", True))),
        "enable_raag": bool(raw.get("enable_raag", True)),
        "enable_lyrics": bool(raw.get("enable_lyrics", False)),
        "enable_wellness": bool(raw.get("enable_wellness", True)),
        "whisper_model": str(raw.get("whisper_model") or raw.get("lyrics_model") or "base"),
        "lyrics_language": str(raw.get("lyrics_language") or "auto"),
        "local_files_only": bool(raw.get("local_files_only", cfg.ai_local_files_only)),
    }


@analysis_bp.post("/songs/<uuid:song_id>/analyze")
@require_auth
def submit_song_analysis(song_id: uuid.UUID):
    cfg = get_config()
    body = request.get_json(silent=True) or {}
    opts = _parse_options_dict(body)

    with db_session_scope() as session:
        song = get_owned_song(session, g.current_user_id, song_id)
        if song is None:
            return jsonify({"error": "not_found", "message": "Song not found."}), 404

        active_count = len(
            session.scalars(
                select(AnalysisJob).where(
                    AnalysisJob.owner_id == g.current_user_id,
                    AnalysisJob.status.in_(["queued", "running"]),
                )
            ).all()
        )
        if active_count >= cfg.max_concurrent_jobs * 3:
            return jsonify({"error": "too_many_jobs", "message": "Too many active queued/running jobs for this user."}), 429

        job = create_analysis_job_record(
            session,
            owner_id=g.current_user_id,
            song_id=song_id,
            execution_profile=opts["execution_profile"],
            requested_modules={k: v for k, v in opts.items() if k.startswith("enable_")},
            options_snapshot=opts,
        )
        job_id_str = str(job.job_id)

    async_res = run_analysis_job_task.delay(job_id_str)
    with db_session_scope() as session:
        j = session.get(AnalysisJob, uuid.UUID(job_id_str))
        if j is not None:
            j.celery_task_id = async_res.id
        job_out = _serialize_job(j) if j else {"job_id": job_id_str, "status": "queued"}
    return jsonify({"job": job_out}), 202


@analysis_bp.post("/batch-analyze")
@require_auth
def submit_batch_analysis():
    cfg = get_config()
    songs_to_queue: list[uuid.UUID] = []
    title = "Batch Audio Analysis"
    opts_raw: dict[str, Any] = {}

    if request.files:
        files = request.files.getlist("files")
        if not files or len(files) > cfg.max_batch_files:
            return jsonify({"error": "bad_request", "message": f"Batch must contain 1 to {cfg.max_batch_files} files."}), 400
        rights = str(request.form.get("rights_confirmed") or "false").strip().lower() in {"1", "true", "yes"}
        title = str(request.form.get("title") or "Batch Upload")[:255]
        opts_raw["execution_profile"] = request.form.get("execution_profile", cfg.execution_profile)
        try:
            with db_session_scope() as session:
                user = session.get(User, g.current_user_id)
                if user is None:
                    return jsonify({"error": "unauthorized", "message": "User not found."}), 401
                for f in files:
                    song, _ = ingest_authorized_upload_for_user(
                        session, user, f.read(), f.filename or "track.wav", "", rights, []
                    )
                    songs_to_queue.append(song.song_id)
        except (AudioValidationError, AudioDecodingError) as exc:
            return jsonify({"error": "validation_error", "message": str(exc)}), 400
        except PermissionError as exc:
            return jsonify({"error": "quota_exceeded", "message": str(exc)}), 413
    else:
        body = request.get_json(silent=True) or {}
        raw_ids = body.get("song_ids") or []
        if not raw_ids or len(raw_ids) > cfg.max_batch_files:
            return jsonify({"error": "bad_request", "message": f"Supply 1 to {cfg.max_batch_files} song_ids."}), 400
        title = str(body.get("title") or title)[:255]
        opts_raw = dict(body)
        with db_session_scope() as session:
            for sid_str in raw_ids:
                try:
                    sid = uuid.UUID(str(sid_str))
                except ValueError:
                    return jsonify({"error": "bad_request", "message": "Invalid song_id format."}), 400
                if get_owned_song(session, g.current_user_id, sid) is None:
                    return jsonify({"error": "not_found", "message": "One or more song_ids not found."}), 404
                songs_to_queue.append(sid)

    opts = _parse_options_dict(opts_raw)
    job_ids: list[str] = []
    with db_session_scope() as session:
        batch = BatchJob(
            owner_id=g.current_user_id,
            title=title,
            total_tracks=len(songs_to_queue),
            requested_modules={k: v for k, v in opts.items() if k.startswith("enable_")},
            status="queued",
        )
        session.add(batch)
        session.flush()
        batch_id_str = str(batch.batch_id)
        for sid in songs_to_queue:
            job = create_analysis_job_record(
                session,
                owner_id=g.current_user_id,
                song_id=sid,
                execution_profile=opts["execution_profile"],
                requested_modules=batch.requested_modules,
                options_snapshot=opts,
                batch_id=batch.batch_id,
            )
            job_ids.append(str(job.job_id))

    for jid in job_ids:
        async_res = run_analysis_job_task.delay(jid)
        with db_session_scope() as session:
            j = session.get(AnalysisJob, uuid.UUID(jid))
            if j is not None:
                j.celery_task_id = async_res.id

    return jsonify({"batch_id": batch_id_str, "job_ids": job_ids, "total_tracks": len(job_ids)}), 202


@analysis_bp.get("/batches/<uuid:batch_id>")
@require_auth
def get_batch_status(batch_id: uuid.UUID):
    with db_session_scope() as session:
        batch = session.get(BatchJob, batch_id)
        if batch is None or batch.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Batch not found."}), 404
        jobs = list(session.scalars(select(AnalysisJob).where(AnalysisJob.batch_id == batch_id)).all())
        return (
            jsonify(
                {
                    "batch_id": str(batch.batch_id),
                    "title": batch.title,
                    "status": batch.status,
                    "total_tracks": batch.total_tracks,
                    "jobs": [_serialize_job(j) for j in jobs],
                }
            ),
            200,
        )


@analysis_bp.get("/jobs")
@require_auth
def list_jobs():
    with db_session_scope() as session:
        jobs = list(
            session.scalars(
                select(AnalysisJob)
                .where(AnalysisJob.owner_id == g.current_user_id)
                .order_by(desc(AnalysisJob.created_at))
                .limit(100)
            ).all()
        )
        return jsonify({"jobs": [_serialize_job(j) for j in jobs]}), 200


@analysis_bp.get("/jobs/<uuid:job_id>")
@require_auth
def get_job(job_id: uuid.UUID):
    with db_session_scope() as session:
        job = session.get(AnalysisJob, job_id)
        if job is None or job.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Job not found."}), 404
        return jsonify({"job": _serialize_job(job)}), 200


@analysis_bp.post("/jobs/<uuid:job_id>/cancel")
@require_auth
def cancel_job(job_id: uuid.UUID):
    with db_session_scope() as session:
        job = session.get(AnalysisJob, job_id)
        if job is None or job.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Job not found."}), 404
        if job.status in {"completed", "partially_completed", "failed", "cancelled"}:
            return jsonify({"error": "conflict", "message": f"Job is already in terminal state '{job.status}'."}), 409
        if job.status == "queued":
            job.status = "cancelled"
            job.current_stage = "cancelled"
            job.completed_at = utc_now()
        else:
            job.status = "cancellation_requested"
            job.current_stage = "cancellation_requested"
        write_audit_log(session, "analysis.cancel", "analysis_job", str(job_id), actor_user_id=g.current_user_id)
        return jsonify({"job": _serialize_job(job)}), 200


@analysis_bp.post("/jobs/<uuid:job_id>/retry")
@require_auth
def retry_job(job_id: uuid.UUID):
    with db_session_scope() as session:
        old_job = session.get(AnalysisJob, job_id)
        if old_job is None or old_job.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Job not found."}), 404
        if old_job.status not in {"failed", "cancelled"}:
            return jsonify({"error": "conflict", "message": "Only failed or cancelled jobs can be retried."}), 409
        new_job = create_analysis_job_record(
            session,
            owner_id=g.current_user_id,
            song_id=old_job.song_id,
            execution_profile=old_job.execution_profile,
            requested_modules=old_job.requested_modules,
            options_snapshot=old_job.options_snapshot,
            batch_id=old_job.batch_id,
        )
        new_job.retry_count = old_job.retry_count + 1
        new_job_id = str(new_job.job_id)

    async_res = run_analysis_job_task.delay(new_job_id)
    with db_session_scope() as session:
        nj = session.get(AnalysisJob, uuid.UUID(new_job_id))
        if nj is not None:
            nj.celery_task_id = async_res.id
        return jsonify({"job": _serialize_job(nj)}), 202


@analysis_bp.get("/songs/<uuid:song_id>/analyses")
@require_auth
def list_song_analyses(song_id: uuid.UUID):
    with db_session_scope() as session:
        if get_owned_song(session, g.current_user_id, song_id) is None:
            return jsonify({"error": "not_found", "message": "Song not found."}), 404
        runs = list(
            session.scalars(
                select(AnalysisRun).where(AnalysisRun.song_id == song_id).order_by(desc(AnalysisRun.created_at))
            ).all()
        )
        return (
            jsonify(
                {
                    "runs": [
                        {
                            "run_id": str(r.run_id),
                            "job_id": str(r.job_id),
                            "schema_version": r.schema_version,
                            "execution_profile": r.execution_profile,
                            "completed_modules": r.completed_modules,
                            "failed_modules": r.failed_modules,
                            "disabled_modules": r.disabled_modules,
                            "processing_duration_sec": r.processing_duration_sec,
                            "created_at": r.created_at.isoformat(),
                        }
                        for r in runs
                    ]
                }
            ),
            200,
        )


@analysis_bp.get("/songs/<uuid:song_id>/analysis")
@require_auth
def get_song_analysis(song_id: uuid.UUID):
    run_id_param = request.args.get("run_id")
    with db_session_scope() as session:
        if get_owned_song(session, g.current_user_id, song_id) is None:
            return jsonify({"error": "not_found", "message": "Song not found."}), 404
        stmt = select(AnalysisRun).where(AnalysisRun.song_id == song_id, AnalysisRun.owner_id == g.current_user_id)
        if run_id_param:
            try:
                stmt = stmt.where(AnalysisRun.run_id == uuid.UUID(run_id_param))
            except ValueError:
                return jsonify({"error": "bad_request", "message": "Invalid run_id."}), 400
        run = session.scalar(stmt.order_by(desc(AnalysisRun.created_at)))
        if run is None:
            return jsonify({"error": "not_found", "message": "No completed analysis run found for this song."}), 404
        return jsonify({"run_id": str(run.run_id), "created_at": run.created_at.isoformat(), "report": run.report_payload}), 200


@analysis_bp.post("/comparisons")
@require_auth
def compare_owned_songs():
    body = request.get_json(silent=True) or {}
    song_ids = body.get("song_ids") or []
    if len(song_ids) < 2:
        return jsonify({"error": "bad_request", "message": "At least 2 song_ids are required."}), 400
    reports: list[AnalysisReport] = []
    with db_session_scope() as session:
        for sid_str in song_ids:
            try:
                sid = uuid.UUID(str(sid_str))
            except ValueError:
                return jsonify({"error": "bad_request", "message": "Invalid song_id."}), 400
            if get_owned_song(session, g.current_user_id, sid) is None:
                return jsonify({"error": "not_found", "message": "One or more songs not found."}), 404
            run = session.scalar(
                select(AnalysisRun).where(AnalysisRun.song_id == sid).order_by(desc(AnalysisRun.created_at))
            )
            if run is None:
                return jsonify({"error": "conflict", "message": f"Song {sid} has no completed analysis run."}), 409
            reports.append(AnalysisReport.model_validate(run.report_payload))
    return jsonify(compute_similarity_matrix(reports)), 200
