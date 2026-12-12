"""Report generation (PDF, XLSX, JSON, CSV, SRT, VTT, LRC, TXT), history, download & deletion routes."""

from __future__ import annotations

import uuid

from flask import Blueprint, Response, g, jsonify, request
from sqlalchemy import desc, select

from backend.middleware.auth_middleware import require_auth
from backend.repositories.platform_repo import get_owned_song, write_audit_log
from backend.storage_backend import get_private_storage
from core.schemas import AnalysisReport
from database.models import AnalysisRun, BatchJob, GeneratedReport
from database.session import db_session_scope
from reports.excel_exporter import generate_batch_excel_report, generate_excel_report
from reports.exporters import (
    export_lyrics_lrc,
    export_lyrics_plain_txt,
    export_lyrics_srt,
    export_lyrics_timestamped_txt,
    export_lyrics_vtt,
    export_report_csv,
    export_report_json,
)
from reports.pdf_exporter import generate_pdf_report

reports_bp = Blueprint("reports_v1", __name__, url_prefix="/api/v1/reports")

_MIME_TYPES = {
    "pdf": "application/pdf",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "batch_xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "json": "application/json; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "vtt": "text/vtt; charset=utf-8",
    "lrc": "text/plain; charset=utf-8",
}


def _serialize_report_row(rec: GeneratedReport) -> dict:
    return {
        "report_id": str(rec.report_id),
        "song_id": str(rec.song_id) if rec.song_id else None,
        "batch_id": str(rec.batch_id) if rec.batch_id else None,
        "run_id": str(rec.run_id) if rec.run_id else None,
        "format": rec.format,
        "ui_language": rec.ui_language,
        "included_sections": rec.included_sections,
        "include_lyrics": rec.include_lyrics,
        "include_research": rec.include_research,
        "file_size_bytes": rec.file_size_bytes,
        "created_at": rec.created_at.isoformat(),
    }


@reports_bp.post("")
@require_auth
def create_report():
    body = request.get_json(silent=True) or {}
    fmt = str(body.get("format") or "pdf").strip().lower()
    if fmt not in _MIME_TYPES:
        return jsonify({"error": "bad_request", "message": f"Unsupported report format '{fmt}'."}), 400

    ui_lang = str(body.get("ui_language") or "en").strip().lower()
    include_sections = body.get("include_sections")
    include_lyrics = bool(body.get("include_lyrics", True))
    include_research = bool(body.get("include_research", True))
    include_arrays = bool(body.get("include_arrays", False))

    batch_id_raw = body.get("batch_id")
    song_id_raw = body.get("song_id")
    run_id_raw = body.get("run_id")

    with db_session_scope() as session:
        if fmt == "batch_xlsx" or batch_id_raw:
            try:
                bid = uuid.UUID(str(batch_id_raw))
            except ValueError:
                return jsonify({"error": "bad_request", "message": "Valid batch_id is required for batch_xlsx."}), 400
            batch = session.get(BatchJob, bid)
            if batch is None or batch.owner_id != g.current_user_id:
                return jsonify({"error": "not_found", "message": "Batch not found."}), 404
            runs = list(
                session.scalars(
                    select(AnalysisRun)
                    .where(AnalysisRun.owner_id == g.current_user_id)
                    .join(AnalysisRun.job)
                    .where(AnalysisRun.job.has(batch_id=bid))
                ).all()
            )
            reps = [AnalysisReport.model_validate(r.report_payload) for r in runs]
            out_bytes = generate_batch_excel_report(reps)
            ext = "xlsx"
            song_uuid, run_uuid, batch_uuid = None, None, bid
        else:
            try:
                sid = uuid.UUID(str(song_id_raw))
            except ValueError:
                return jsonify({"error": "bad_request", "message": "Valid song_id is required."}), 400
            if get_owned_song(session, g.current_user_id, sid) is None:
                return jsonify({"error": "not_found", "message": "Song not found."}), 404
            stmt = select(AnalysisRun).where(AnalysisRun.song_id == sid, AnalysisRun.owner_id == g.current_user_id)
            if run_id_raw:
                try:
                    stmt = stmt.where(AnalysisRun.run_id == uuid.UUID(str(run_id_raw)))
                except ValueError:
                    return jsonify({"error": "bad_request", "message": "Invalid run_id."}), 400
            run = session.scalar(stmt.order_by(desc(AnalysisRun.created_at)))
            if run is None:
                return jsonify({"error": "conflict", "message": "No completed analysis run available for this song."}), 409

            rep = AnalysisReport.model_validate(run.report_payload)
            song_uuid, run_uuid, batch_uuid = sid, run.run_id, None

            if fmt == "pdf":
                out_bytes = generate_pdf_report(
                    rep,
                    ui_language=ui_lang,
                    include_sections=include_sections,
                    include_lyrics=include_lyrics,
                    include_research=include_research,
                )
                ext = "pdf"
            elif fmt == "xlsx":
                out_bytes = generate_excel_report(
                    rep,
                    include_sections=include_sections,
                    include_lyrics=include_lyrics,
                    include_research=include_research,
                )
                ext = "xlsx"
            elif fmt == "json":
                out_bytes = export_report_json(rep, include_arrays=include_arrays).encode("utf-8")
                ext = "json"
            elif fmt == "csv":
                out_bytes = export_report_csv(rep).encode("utf-8")
                ext = "csv"
            elif fmt == "txt":
                out_bytes = (
                    export_lyrics_timestamped_txt(rep) if body.get("timestamped") else export_lyrics_plain_txt(rep)
                ).encode("utf-8")
                ext = "txt"
            elif fmt == "srt":
                out_bytes = export_lyrics_srt(rep).encode("utf-8")
                ext = "srt"
            elif fmt == "vtt":
                out_bytes = export_lyrics_vtt(rep).encode("utf-8")
                ext = "vtt"
            else:
                out_bytes = export_lyrics_lrc(rep).encode("utf-8")
                ext = "lrc"

    storage = get_private_storage()
    s_key, s_sha, s_size = storage.save_bytes(str(g.current_user_id), "reports", ext, out_bytes)

    with db_session_scope() as session:
        rec = GeneratedReport(
            owner_id=g.current_user_id,
            song_id=song_uuid,
            batch_id=batch_uuid,
            run_id=run_uuid,
            format=fmt,
            ui_language=ui_lang[:8],
            included_sections=list(include_sections or []),
            include_lyrics=include_lyrics,
            include_research=include_research,
            storage_key=s_key,
            file_size_bytes=s_size,
            sha256=s_sha,
        )
        session.add(rec)
        session.flush()
        write_audit_log(session, "report.generate", "report", str(rec.report_id), actor_user_id=g.current_user_id, details={"format": fmt})
        return jsonify({"report": _serialize_report_row(rec)}), 201


@reports_bp.get("")
@require_auth
def list_reports():
    with db_session_scope() as session:
        rows = list(
            session.scalars(
                select(GeneratedReport)
                .where(GeneratedReport.owner_id == g.current_user_id)
                .order_by(desc(GeneratedReport.created_at))
                .limit(100)
            ).all()
        )
        return jsonify({"reports": [_serialize_report_row(r) for r in rows]}), 200


@reports_bp.get("/<uuid:report_id>/download")
@require_auth
def download_report(report_id: uuid.UUID):
    with db_session_scope() as session:
        rec = session.get(GeneratedReport, report_id)
        if rec is None or rec.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Report not found."}), 404
        s_key = rec.storage_key
        fmt = rec.format

    ext = "xlsx" if fmt == "batch_xlsx" else fmt
    data = get_private_storage().read_bytes(str(g.current_user_id), s_key)
    resp = Response(data, mimetype=_MIME_TYPES.get(fmt, "application/octet-stream"))
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Content-Disposition"] = f'attachment; filename="apd_report_{report_id}.{ext}"'
    return resp


@reports_bp.delete("/<uuid:report_id>")
@require_auth
def delete_report(report_id: uuid.UUID):
    with db_session_scope() as session:
        rec = session.get(GeneratedReport, report_id)
        if rec is None or rec.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Report not found."}), 404
        s_key = rec.storage_key
        session.delete(rec)
        write_audit_log(session, "report.delete", "report", str(report_id), actor_user_id=g.current_user_id)

    deleted = get_private_storage().delete_key(str(g.current_user_id), s_key)
    return jsonify({"status": "deleted", "file_deleted": deleted}), 200
