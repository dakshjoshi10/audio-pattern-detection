"""Persistent audio upload, library search/sort/tag, private playback, and deletion routes."""

from __future__ import annotations

import hashlib
import tempfile
import uuid
from pathlib import Path

from flask import Blueprint, Response, g, jsonify, request
from sqlalchemy import select

from backend.middleware.auth_middleware import require_auth
from backend.repositories.platform_repo import (
    create_song_record,
    find_user_song_by_sha256,
    get_owned_song,
    get_owned_song_asset,
    get_user_storage_usage_bytes,
    list_owned_songs,
    write_audit_log,
)
from backend.storage_backend import get_private_storage
from core.audio_loader import AudioDecodingError, AudioValidationError, validate_and_load_audio
from core.config import get_config
from database.models import AudioAsset, User
from database.session import db_session_scope

songs_bp = Blueprint("songs_v1", __name__, url_prefix="/api/v1/songs")


def _serialize_song(song, is_duplicate: bool = False) -> dict:
    return {
        "song_id": str(song.song_id),
        "title": song.title,
        "original_filename": song.original_filename,
        "format": song.format,
        "mime_type": song.mime_type,
        "duration_sec": song.duration_sec,
        "sample_rate": song.sample_rate,
        "channels": song.channels,
        "bit_depth": song.bit_depth,
        "codec": song.codec,
        "decoder_used": song.decoder_used,
        "file_size_bytes": song.file_size_bytes,
        "sha256": song.sha256,
        "tags": list(song.tags or []),
        "rights_confirmed": song.rights_confirmed,
        "analysis_status": song.analysis_status,
        "duplicate_in_library": is_duplicate,
        "created_at": song.created_at.isoformat(),
    }


def ingest_authorized_upload_for_user(
    session,
    user: User,
    file_bytes: bytes,
    filename: str,
    title: str,
    rights_confirmed: bool,
    tags: list[str],
):
    """Shared validation + quota + per-user duplicate + private storage ingestion helper."""
    cfg = get_config()
    if not rights_confirmed:
        raise AudioValidationError("Explicit authorization confirmation (rights_confirmed=true) is required.")
    if not file_bytes:
        raise AudioValidationError("Uploaded audio file is empty.")
    if len(file_bytes) > cfg.max_upload_size_bytes:
        raise AudioValidationError(f"File exceeds maximum limit of {cfg.max_upload_size_mb} MB.")

    used = get_user_storage_usage_bytes(session, user.user_id)
    if used + len(file_bytes) > user.storage_quota_bytes:
        raise PermissionError("User storage quota exceeded. Delete unused songs or reports before uploading.")

    digest = hashlib.sha256(file_bytes).hexdigest()
    dup_song = find_user_song_by_sha256(session, user.user_id, digest)
    if dup_song is not None:
        return dup_song, True

    # Decode and verify real audio signatures/duration safely in isolated temp dir before saving permanently
    ext = Path(filename).suffix.lower().lstrip(".") or "wav"
    clean_title = (title or Path(filename).stem or "Untitled Track").strip()[:255]
    with tempfile.TemporaryDirectory() as td:
        temp_probe = Path(td) / f"probe.{ext}"
        temp_probe.write_bytes(file_bytes)
        loaded = validate_and_load_audio(
            file_bytes=file_bytes,
            original_filename=Path(filename).name,
            stored_path=temp_probe,
            song_id=f"probe_{digest[:12]}",
            title=clean_title,
            rights_confirmed=True,
            config=cfg,
        )

    storage = get_private_storage(cfg)
    storage_key, sha_saved, size_saved = storage.save_bytes(str(user.user_id), "original", loaded.metadata.format, file_bytes)

    song, _asset = create_song_record(
        session=session,
        owner_id=user.user_id,
        title=clean_title,
        original_filename=Path(filename).name,
        audio_format=loaded.metadata.format,
        mime_type=loaded.metadata.mime_type,
        duration_sec=loaded.metadata.duration_sec,
        sample_rate=loaded.metadata.sample_rate,
        channels=loaded.metadata.channels,
        bit_depth=loaded.metadata.bit_depth,
        codec=loaded.metadata.codec,
        decoder_used=loaded.metadata.decoder_used,
        file_size_bytes=size_saved,
        sha256_hex=sha_saved,
        storage_key=storage_key,
        rights_confirmed=True,
        tags=tags,
    )
    return song, False


@songs_bp.post("")
@require_auth
def upload_song():
    if "file" not in request.files:
        return jsonify({"error": "bad_request", "message": "Multipart form field 'file' is required."}), 400
    file_obj = request.files["file"]
    raw_bytes = file_obj.read()
    filename = file_obj.filename or "upload.wav"
    title = str(request.form.get("title") or "").strip()
    rights = str(request.form.get("rights_confirmed") or "false").strip().lower() in {"1", "true", "yes"}
    raw_tags = str(request.form.get("tags") or "")
    tags = [t.strip()[:32] for t in raw_tags.split(",") if t.strip()][:12]

    try:
        with db_session_scope() as session:
            user = session.get(User, g.current_user_id)
            if user is None:
                return jsonify({"error": "unauthorized", "message": "User not found."}), 401
            song, is_dup = ingest_authorized_upload_for_user(session, user, raw_bytes, filename, title, rights, tags)
            return jsonify({"song": _serialize_song(song, is_duplicate=is_dup)}), 200 if is_dup else 201
    except AudioValidationError as exc:
        return jsonify({"error": "validation_error", "message": str(exc)}), 400
    except AudioDecodingError as exc:
        return jsonify({"error": "decoding_error", "message": str(exc)}), 422
    except PermissionError as exc:
        return jsonify({"error": "quota_exceeded", "message": str(exc)}), 413


@songs_bp.get("")
@require_auth
def list_songs():
    q = str(request.args.get("q") or "")
    fmt = str(request.args.get("format") or "")
    tag = str(request.args.get("tag") or "")
    sort_by = str(request.args.get("sort_by") or "created_at")
    sort_dir = str(request.args.get("sort_dir") or "desc")
    limit = min(int(request.args.get("limit") or 50), 100)
    offset = max(int(request.args.get("offset") or 0), 0)

    with db_session_scope() as session:
        songs, total = list_owned_songs(
            session,
            owner_id=g.current_user_id,
            query=q,
            audio_format=fmt,
            tag=tag,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
        return jsonify({"songs": [_serialize_song(s) for s in songs], "total": total, "limit": limit, "offset": offset}), 200


@songs_bp.get("/<uuid:song_id>")
@require_auth
def get_song(song_id: uuid.UUID):
    with db_session_scope() as session:
        song = get_owned_song(session, g.current_user_id, song_id)
        if song is None:
            return jsonify({"error": "not_found", "message": "Song not found."}), 404
        assets = [
            {"asset_kind": a.asset_kind, "format": a.format, "file_size_bytes": a.file_size_bytes}
            for a in session.scalars(select(AudioAsset).where(AudioAsset.song_id == song.song_id)).all()
        ]
        data = _serialize_song(song)
        data["assets"] = assets
        return jsonify({"song": data}), 200


@songs_bp.patch("/<uuid:song_id>")
@require_auth
def update_song(song_id: uuid.UUID):
    body = request.get_json(silent=True) or {}
    with db_session_scope() as session:
        song = get_owned_song(session, g.current_user_id, song_id)
        if song is None:
            return jsonify({"error": "not_found", "message": "Song not found."}), 404
        if "title" in body and isinstance(body["title"], str) and body["title"].strip():
            song.title = body["title"].strip()[:255]
        if "tags" in body and isinstance(body["tags"], list):
            song.tags = [str(x).strip()[:32] for x in body["tags"] if str(x).strip()][:12]
        return jsonify({"song": _serialize_song(song)}), 200


@songs_bp.get("/<uuid:song_id>/audio")
@require_auth
def download_or_play_audio(song_id: uuid.UUID):
    kind = str(request.args.get("asset_kind") or "original").strip()
    with db_session_scope() as session:
        song = get_owned_song(session, g.current_user_id, song_id)
        if song is None:
            return jsonify({"error": "not_found", "message": "Song not found."}), 404
        asset = get_owned_song_asset(session, g.current_user_id, song_id, kind=kind)
        if asset is None:
            return jsonify({"error": "not_found", "message": f"Audio asset '{kind}' not found."}), 404
        storage_key = asset.storage_key
        mime = asset.mime_type
        ext = asset.format

    data = get_private_storage().read_bytes(str(g.current_user_id), storage_key)
    resp = Response(data, mimetype=mime)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Content-Disposition"] = f'inline; filename="{song_id}_{kind}.{ext}"'
    return resp


@songs_bp.delete("/<uuid:song_id>")
@require_auth
def delete_song(song_id: uuid.UUID):
    storage = get_private_storage()
    with db_session_scope() as session:
        song = get_owned_song(session, g.current_user_id, song_id)
        if song is None:
            return jsonify({"error": "not_found", "message": "Song not found."}), 404
        keys = [a.storage_key for a in session.scalars(select(AudioAsset).where(AudioAsset.song_id == song_id)).all()]
        session.delete(song)
        write_audit_log(session, "song.delete", "song", str(song_id), actor_user_id=g.current_user_id)

    deleted_count = 0
    for k in keys:
        if storage.delete_key(str(g.current_user_id), k):
            deleted_count += 1
    return jsonify({"status": "deleted", "song_id": str(song_id), "deleted_files": deleted_count}), 200
