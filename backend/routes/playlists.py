"""Persistent private playlists, listening preferences, and wellness library recommendation routes."""

from __future__ import annotations

import uuid

from flask import Blueprint, g, jsonify, request
from sqlalchemy import desc, select

from backend.middleware.auth_middleware import require_auth
from backend.repositories.platform_repo import (
    get_owned_song,
    upsert_listening_preferences,
    write_audit_log,
)
from core.schemas import AnalysisReport, UserListeningPreferences
from database.models import AnalysisRun, Playlist, PlaylistItem, Song, UserListeningPreference
from database.session import db_session_scope
from engines.wellness_engine import recommend_from_library

playlists_bp = Blueprint("playlists_v1", __name__, url_prefix="/api/v1")


def _serialize_playlist(pl: Playlist) -> dict:
    return {
        "playlist_id": str(pl.playlist_id),
        "name": pl.name,
        "collection_type": pl.collection_type,
        "description": pl.description,
        "tracks": [
            {"song_id": str(it.song_id), "position": it.position, "title": it.song.title if it.song else ""}
            for it in pl.items
        ],
        "created_at": pl.created_at.isoformat(),
        "updated_at": pl.updated_at.isoformat(),
    }


@playlists_bp.get("/preferences")
@require_auth
def get_preferences():
    with db_session_scope() as session:
        pref = session.scalar(select(UserListeningPreference).where(UserListeningPreference.user_id == g.current_user_id))
        if pref is None:
            return jsonify({"preferences": UserListeningPreferences().model_dump()}), 200
        return (
            jsonify(
                {
                    "preferences": UserListeningPreferences(
                        preferred_context=pref.preferred_context,
                        preferred_language=pref.preferred_language,
                        vocal_instrumental_pref=pref.vocal_instrumental_pref,
                        preferred_energy=pref.preferred_energy,
                        tempo_min_bpm=pref.tempo_min_bpm,
                        tempo_max_bpm=pref.tempo_max_bpm,
                        preferred_tradition=pref.preferred_tradition,
                        preferred_genre=pref.preferred_genre,
                        use_lyrics_influence=pref.use_lyrics_influence,
                    ).model_dump()
                }
            ),
            200,
        )


@playlists_bp.put("/preferences")
@require_auth
def update_preferences():
    body = request.get_json(silent=True) or {}
    with db_session_scope() as session:
        pref = upsert_listening_preferences(session, g.current_user_id, body)
        return (
            jsonify(
                {
                    "preferences": {
                        "preferred_context": pref.preferred_context,
                        "preferred_language": pref.preferred_language,
                        "vocal_instrumental_pref": pref.vocal_instrumental_pref,
                        "preferred_energy": pref.preferred_energy,
                        "tempo_min_bpm": pref.tempo_min_bpm,
                        "tempo_max_bpm": pref.tempo_max_bpm,
                        "preferred_tradition": pref.preferred_tradition,
                        "preferred_genre": pref.preferred_genre,
                        "use_lyrics_influence": pref.use_lyrics_influence,
                    }
                }
            ),
            200,
        )


@playlists_bp.get("/wellness/library-recommendations")
@require_auth
def get_library_wellness_recommendations():
    target_ctx = str(request.args.get("context") or "Relaxation")
    with db_session_scope() as session:
        pref_row = session.scalar(select(UserListeningPreference).where(UserListeningPreference.user_id == g.current_user_id))
        prefs = (
            UserListeningPreferences(
                preferred_context=pref_row.preferred_context,
                preferred_language=pref_row.preferred_language,
                vocal_instrumental_pref=pref_row.vocal_instrumental_pref,
                preferred_energy=pref_row.preferred_energy,
                tempo_min_bpm=pref_row.tempo_min_bpm,
                tempo_max_bpm=pref_row.tempo_max_bpm,
                preferred_tradition=pref_row.preferred_tradition,
                preferred_genre=pref_row.preferred_genre,
                use_lyrics_influence=pref_row.use_lyrics_influence,
            )
            if pref_row is not None
            else UserListeningPreferences(preferred_context=target_ctx)
        )
        songs = list(session.scalars(select(Song).where(Song.owner_id == g.current_user_id)).all())
        reports_map: dict[str, AnalysisReport] = {}
        for s in songs:
            run = session.scalar(
                select(AnalysisRun).where(AnalysisRun.song_id == s.song_id).order_by(desc(AnalysisRun.created_at))
            )
            if run is not None:
                reports_map[str(s.song_id)] = AnalysisReport.model_validate(run.report_payload)

    ranked = recommend_from_library(reports_map, target_context=target_ctx, preferences=prefs)
    return (
        jsonify(
            {
                "target_context": target_ctx,
                "disclaimer": "Uncalibrated heuristic listening-context suitability scores; not clinical or therapeutic recommendations.",
                "recommendations": [r.model_dump(mode="json") for r in ranked],
            }
        ),
        200,
    )


@playlists_bp.get("/playlists")
@require_auth
def list_playlists():
    with db_session_scope() as session:
        pls = list(
            session.scalars(
                select(Playlist).where(Playlist.owner_id == g.current_user_id).order_by(desc(Playlist.updated_at))
            ).all()
        )
        return jsonify({"playlists": [_serialize_playlist(p) for p in pls]}), 200


@playlists_bp.post("/playlists")
@require_auth
def create_playlist():
    body = request.get_json(silent=True) or {}
    name = str(body.get("name") or "").strip()
    if not name:
        return jsonify({"error": "bad_request", "message": "Playlist name is required."}), 400
    ctype = str(body.get("collection_type") or "manual")[:64]
    desc_txt = str(body.get("description") or "")[:500]
    with db_session_scope() as session:
        pl = Playlist(owner_id=g.current_user_id, name=name[:160], collection_type=ctype, description=desc_txt)
        session.add(pl)
        session.flush()
        write_audit_log(session, "playlist.create", "playlist", str(pl.playlist_id), actor_user_id=g.current_user_id)
        return jsonify({"playlist": _serialize_playlist(pl)}), 201


@playlists_bp.patch("/playlists/<uuid:playlist_id>")
@require_auth
def update_playlist(playlist_id: uuid.UUID):
    body = request.get_json(silent=True) or {}
    with db_session_scope() as session:
        pl = session.get(Playlist, playlist_id)
        if pl is None or pl.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Playlist not found."}), 404
        if "name" in body and str(body["name"]).strip():
            pl.name = str(body["name"]).strip()[:160]
        if "description" in body:
            pl.description = str(body["description"] or "")[:500]
        if "collection_type" in body and str(body["collection_type"]).strip():
            pl.collection_type = str(body["collection_type"]).strip()[:64]
        return jsonify({"playlist": _serialize_playlist(pl)}), 200


@playlists_bp.delete("/playlists/<uuid:playlist_id>")
@require_auth
def delete_playlist(playlist_id: uuid.UUID):
    with db_session_scope() as session:
        pl = session.get(Playlist, playlist_id)
        if pl is None or pl.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Playlist not found."}), 404
        session.delete(pl)
        write_audit_log(session, "playlist.delete", "playlist", str(playlist_id), actor_user_id=g.current_user_id)
        return jsonify({"status": "deleted"}), 200


@playlists_bp.post("/playlists/<uuid:playlist_id>/tracks")
@require_auth
def add_track_to_playlist(playlist_id: uuid.UUID):
    body = request.get_json(silent=True) or {}
    try:
        song_id = uuid.UUID(str(body.get("song_id") or ""))
    except ValueError:
        return jsonify({"error": "bad_request", "message": "Valid song_id is required."}), 400

    with db_session_scope() as session:
        pl = session.get(Playlist, playlist_id)
        if pl is None or pl.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Playlist not found."}), 404
        if get_owned_song(session, g.current_user_id, song_id) is None:
            return jsonify({"error": "not_found", "message": "Song not found in your library."}), 404
        existing = session.scalar(
            select(PlaylistItem).where(PlaylistItem.playlist_id == playlist_id, PlaylistItem.song_id == song_id)
        )
        if existing is None:
            pos = len(pl.items) + 1
            session.add(PlaylistItem(playlist_id=playlist_id, song_id=song_id, position=pos))
            session.flush()
            session.refresh(pl)
        return jsonify({"playlist": _serialize_playlist(pl)}), 200


@playlists_bp.delete("/playlists/<uuid:playlist_id>/tracks/<uuid:song_id>")
@require_auth
def remove_track_from_playlist(playlist_id: uuid.UUID, song_id: uuid.UUID):
    with db_session_scope() as session:
        pl = session.get(Playlist, playlist_id)
        if pl is None or pl.owner_id != g.current_user_id:
            return jsonify({"error": "not_found", "message": "Playlist not found."}), 404
        item = session.scalar(
            select(PlaylistItem).where(PlaylistItem.playlist_id == playlist_id, PlaylistItem.song_id == song_id)
        )
        if item is None:
            return jsonify({"error": "not_found", "message": "Track is not in playlist."}), 404
        session.delete(item)
        session.flush()
        session.refresh(pl)
        return jsonify({"playlist": _serialize_playlist(pl)}), 200
