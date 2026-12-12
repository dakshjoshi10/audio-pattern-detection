"""Persistent lyrics transcription, revision history, restore, and multilingual translation routes."""

from __future__ import annotations

import uuid

from flask import Blueprint, g, jsonify, request
from sqlalchemy import desc, select

from backend.middleware.auth_middleware import require_auth
from backend.repositories.platform_repo import (
    edit_transcription_with_revision,
    get_owned_song,
    restore_transcription_machine_version,
    write_audit_log,
)
from core.config import get_config
from core.schemas import LyricsTranscriptionResult, ModuleStatus, TranscriptSegment
from database.models import Transcription, TranscriptionRevision, TranslationResultRecord
from database.session import db_session_scope
from engines.translation import translate_lyrics

lyrics_bp = Blueprint("lyrics_v1", __name__, url_prefix="/api/v1/songs")


def _serialize_transcription(tr: Transcription, revisions: list, translations: list) -> dict:
    return {
        "transcription_id": str(tr.transcription_id),
        "song_id": str(tr.song_id),
        "model_name": tr.model_name,
        "model_version": tr.model_version,
        "source_used": tr.source_used,
        "requested_language": tr.requested_language,
        "detected_language": tr.detected_language,
        "language_selection_mode": tr.language_selection_mode,
        "has_user_edits": tr.has_user_edits,
        "is_gujarati_experimental": tr.is_gujarati_experimental,
        "machine_segments": tr.machine_segments,
        "active_segments": tr.active_segments,
        "machine_full_text": tr.machine_full_text,
        "active_full_text": tr.active_full_text,
        "revisions": [
            {
                "revision_id": str(rev.revision_id),
                "revision_number": rev.revision_number,
                "action": rev.action,
                "created_at": rev.created_at.isoformat(),
            }
            for rev in revisions
        ],
        "translations": [
            {
                "translation_id": str(trec.translation_id),
                "source_language": trec.source_language,
                "target_language": trec.target_language,
                "model_name": trec.model_name,
                "license_tag": trec.license_tag,
                "is_stale": trec.is_stale,
                "translated_full_text": trec.translated_full_text,
                "segments": trec.segments,
                "created_at": trec.created_at.isoformat(),
            }
            for trec in translations
        ],
    }


@lyrics_bp.get("/<uuid:song_id>/lyrics")
@require_auth
def get_song_lyrics(song_id: uuid.UUID):
    with db_session_scope() as session:
        if get_owned_song(session, g.current_user_id, song_id) is None:
            return jsonify({"error": "not_found", "message": "Song not found."}), 404
        tr = session.scalar(
            select(Transcription)
            .where(Transcription.song_id == song_id, Transcription.owner_id == g.current_user_id)
            .order_by(desc(Transcription.created_at))
        )
        if tr is None:
            return jsonify({"error": "not_found", "message": "No transcription saved for this track."}), 404
        revs = list(
            session.scalars(
                select(TranscriptionRevision)
                .where(TranscriptionRevision.transcription_id == tr.transcription_id)
                .order_by(TranscriptionRevision.revision_number)
            ).all()
        )
        trans = list(
            session.scalars(
                select(TranslationResultRecord)
                .where(TranslationResultRecord.transcription_id == tr.transcription_id)
                .order_by(desc(TranslationResultRecord.created_at))
            ).all()
        )
        return jsonify({"transcription": _serialize_transcription(tr, revs, trans)}), 200


@lyrics_bp.put("/<uuid:song_id>/lyrics")
@require_auth
def update_song_lyrics(song_id: uuid.UUID):
    body = request.get_json(silent=True) or {}
    segments = body.get("segments")
    if not isinstance(segments, list) or not segments:
        return jsonify({"error": "bad_request", "message": "Non-empty segments array is required."}), 400
    try:
        with db_session_scope() as session:
            if get_owned_song(session, g.current_user_id, song_id) is None:
                return jsonify({"error": "not_found", "message": "Song not found."}), 404
            tr = edit_transcription_with_revision(session, g.current_user_id, song_id, segments)
            revs = list(
                session.scalars(
                    select(TranscriptionRevision)
                    .where(TranscriptionRevision.transcription_id == tr.transcription_id)
                    .order_by(TranscriptionRevision.revision_number)
                ).all()
            )
            trans = list(
                session.scalars(
                    select(TranslationResultRecord).where(TranslationResultRecord.transcription_id == tr.transcription_id)
                ).all()
            )
            return jsonify({"transcription": _serialize_transcription(tr, revs, trans)}), 200
    except ValueError as exc:
        return jsonify({"error": "not_found", "message": str(exc)}), 404


@lyrics_bp.post("/<uuid:song_id>/lyrics/restore")
@require_auth
def restore_song_lyrics(song_id: uuid.UUID):
    try:
        with db_session_scope() as session:
            if get_owned_song(session, g.current_user_id, song_id) is None:
                return jsonify({"error": "not_found", "message": "Song not found."}), 404
            tr = restore_transcription_machine_version(session, g.current_user_id, song_id)
            revs = list(
                session.scalars(
                    select(TranscriptionRevision)
                    .where(TranscriptionRevision.transcription_id == tr.transcription_id)
                    .order_by(TranscriptionRevision.revision_number)
                ).all()
            )
            trans = list(
                session.scalars(
                    select(TranslationResultRecord).where(TranslationResultRecord.transcription_id == tr.transcription_id)
                ).all()
            )
            return jsonify({"transcription": _serialize_transcription(tr, revs, trans)}), 200
    except ValueError as exc:
        return jsonify({"error": "not_found", "message": str(exc)}), 404


@lyrics_bp.post("/<uuid:song_id>/lyrics/translate")
@require_auth
def translate_song_lyrics(song_id: uuid.UUID):
    body = request.get_json(silent=True) or {}
    target_lang = str(body.get("target_language") or "en").strip().lower()
    src_override = str(body.get("source_language_override") or "auto").strip().lower()
    cfg = get_config()

    with db_session_scope() as session:
        if get_owned_song(session, g.current_user_id, song_id) is None:
            return jsonify({"error": "not_found", "message": "Song not found."}), 404
        tr = session.scalar(
            select(Transcription)
            .where(Transcription.song_id == song_id, Transcription.owner_id == g.current_user_id)
            .order_by(desc(Transcription.created_at))
        )
        if tr is None:
            return jsonify({"error": "not_found", "message": "No transcription saved for this track."}), 404
        segs = [TranscriptSegment.model_validate(s) for s in tr.active_segments]
        lyr_schema = LyricsTranscriptionResult(
            status=ModuleStatus.COMPLETED,
            display_status="Loaded from DB",
            detected_language=tr.detected_language,
            active_segments=segs,
            active_full_text=tr.active_full_text,
        )
        tr_id = tr.transcription_id

    res = translate_lyrics(
        lyrics_res=lyr_schema,
        target_language=target_lang,
        source_language_override=src_override,
        model_id=cfg.translation_model_id,
        local_files_only=cfg.ai_local_files_only,
        allow_noncommercial=cfg.allow_noncommercial_models,
        unload_after=True,
    )
    if res.status in {ModuleStatus.DISABLED, ModuleStatus.FAILED, ModuleStatus.UNABLE_TO_DETERMINE}:
        code = 403 if res.status == ModuleStatus.DISABLED else 422
        return jsonify({"error": "translation_unavailable", "message": res.unable_to_determine_reason or res.display_status}), code

    with db_session_scope() as session:
        trec = TranslationResultRecord(
            transcription_id=tr_id,
            song_id=song_id,
            model_name=res.model_name,
            license_tag="CC-BY-NC-4.0",
            source_language=res.source_language,
            target_language=res.target_language,
            used_pivot=res.used_pivot,
            is_stale=False,
            translated_full_text=res.translated_full_text,
            segments=[s.model_dump(mode="json") for s in res.segments],
            limitations=res.limitations,
        )
        session.add(trec)
        write_audit_log(session, "lyrics.translate", "translation", str(trec.translation_id), actor_user_id=g.current_user_id)
        return jsonify({"translation": res.model_dump(mode="json"), "translation_id": str(trec.translation_id)}), 201
