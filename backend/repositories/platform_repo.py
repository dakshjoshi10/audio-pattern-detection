"""SQLAlchemy repository functions enforcing strict per-user ownership, RBAC boundaries,
audit sanitization, transcription revision provenance, and normalized analysis persistence."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import desc, func, or_, select
from sqlalchemy.orm import Session

from backend.security.auth import (
    AuthenticationError,
    generate_refresh_token,
    hash_password,
    issue_access_token,
    redact_sensitive,
    sha256_token,
    verify_password,
)
from core.config import get_config
from core.schemas import AnalysisReport, ModuleStatus
from database.base import utc_now
from database.models import (
    AnalysisJob,
    AnalysisRun,
    AudioAsset,
    AuditLog,
    AuthSession,
    BatchJob,
    GeneratedReport,
    ModelProvenance,
    ModuleAnalysisResult,
    Playlist,
    PlaylistItem,
    RaagCandidateRecord,
    RaagSegmentRecord,
    Song,
    Transcription,
    TranscriptionRevision,
    TranslationResultRecord,
    User,
    UserListeningPreference,
    UserRole,
    VocalStem,
    WellnessResultRecord,
)
from database.seed import seed_roles


# ---------------------------------------------------------------------------
# Audit Logging (Sanitized — never logs secrets, tokens, or raw lyrics/audio)
# ---------------------------------------------------------------------------

def write_audit_log(
    session: Session,
    action: str,
    resource_type: str,
    resource_id: str = "",
    actor_user_id: Optional[uuid.UUID] = None,
    outcome: str = "success",
    details: Optional[dict[str, Any]] = None,
    ip_prefix: Optional[str] = None,
) -> AuditLog:
    entry = AuditLog(
        actor_user_id=actor_user_id,
        action=action[:64],
        resource_type=resource_type[:64],
        resource_id=str(resource_id)[:96],
        outcome=outcome[:32],
        details=redact_sensitive(details or {}),
        ip_prefix=ip_prefix[:64] if ip_prefix else None,
    )
    session.add(entry)
    session.flush()
    return entry


# ---------------------------------------------------------------------------
# Users & Authentication Sessions
# ---------------------------------------------------------------------------

def register_standard_user(
    session: Session,
    email: str,
    password: str,
    full_name: str = "",
    preferred_ui_language: str = "en",
) -> User:
    clean_email = (email or "").strip().lower()
    if "@" not in clean_email or len(clean_email) < 5:
        raise ValueError("A valid email address is required.")
    if session.scalar(select(User).where(User.email == clean_email)) is not None:
        raise ValueError("An account with this email already exists.")

    cfg = get_config()
    lang = preferred_ui_language if preferred_ui_language in cfg.supported_ui_languages else "en"
    roles = seed_roles(session)
    user = User(
        email=clean_email,
        full_name=(full_name or clean_email.split("@")[0])[:120],
        password_hash=hash_password(password),
        role="standard_user",  # Never allow public signup to assign admin role
        is_active=True,
        preferred_ui_language=lang,
        storage_quota_bytes=cfg.user_storage_quota_bytes,
    )
    session.add(user)
    session.flush()
    session.add(UserRole(user_id=user.user_id, role_id=roles["standard_user"].role_id))
    write_audit_log(session, "user.register", "user", str(user.user_id), actor_user_id=user.user_id)
    return user


def create_auth_session_tokens(
    session: Session,
    user: User,
    ip_prefix: Optional[str] = None,
    user_agent_hash: Optional[str] = None,
    family_id: Optional[uuid.UUID] = None,
) -> dict[str, Any]:
    cfg = get_config()
    raw_refresh = generate_refresh_token()
    now = utc_now()
    auth_sess = AuthSession(
        user_id=user.user_id,
        refresh_token_hash=sha256_token(raw_refresh),
        token_family_id=family_id or uuid.uuid4(),
        issued_at=now,
        expires_at=now + timedelta(seconds=int(cfg.refresh_token_ttl_sec)),
        ip_prefix=ip_prefix,
        user_agent_hash=user_agent_hash,
    )
    session.add(auth_sess)
    session.flush()

    access_token, jti, ttl = issue_access_token(
        user_id=str(user.user_id),
        role=user.role,
        session_id=str(auth_sess.session_id),
    )
    return {
        "access_token": access_token,
        "refresh_token": raw_refresh,
        "token_type": "Bearer",
        "expires_in": ttl,
        "session_id": str(auth_sess.session_id),
        "jti": jti,
    }


def authenticate_with_password(
    session: Session,
    email: str,
    password: str,
    ip_prefix: Optional[str] = None,
    user_agent_hash: Optional[str] = None,
) -> tuple[User, dict[str, Any]]:
    clean_email = (email or "").strip().lower()
    user = session.scalar(select(User).where(User.email == clean_email))
    if user is None:
        write_audit_log(session, "auth.login", "user", "", outcome="failed", details={"reason": "unknown_email"}, ip_prefix=ip_prefix)
        raise AuthenticationError("Invalid email or password.")
    if not user.is_active:
        write_audit_log(session, "auth.login", "user", str(user.user_id), actor_user_id=user.user_id, outcome="denied", details={"reason": "suspended"}, ip_prefix=ip_prefix)
        raise AuthenticationError("Account is suspended.")
    ok, needs_rehash = verify_password(password, user.password_hash)
    if not ok:
        write_audit_log(session, "auth.login", "user", str(user.user_id), actor_user_id=user.user_id, outcome="failed", details={"reason": "bad_password"}, ip_prefix=ip_prefix)
        raise AuthenticationError("Invalid email or password.")

    if needs_rehash:
        user.password_hash = hash_password(password)
    user.last_login_at = utc_now()
    tokens = create_auth_session_tokens(session, user, ip_prefix=ip_prefix, user_agent_hash=user_agent_hash)
    write_audit_log(session, "auth.login", "session", tokens["session_id"], actor_user_id=user.user_id, ip_prefix=ip_prefix)
    return user, tokens


def rotate_refresh_token(
    session: Session,
    raw_refresh_token: str,
    ip_prefix: Optional[str] = None,
) -> tuple[User, dict[str, Any]]:
    if not raw_refresh_token:
        raise AuthenticationError("Refresh token is required.")
    r_hash = sha256_token(raw_refresh_token)
    auth_sess = session.scalar(select(AuthSession).where(AuthSession.refresh_token_hash == r_hash))
    if auth_sess is None:
        raise AuthenticationError("Invalid refresh token.")

    now = utc_now()
    if auth_sess.revoked_at is not None:
        # Refresh token reuse detected -> revoke entire token family immediately
        family_sessions = session.scalars(
            select(AuthSession).where(AuthSession.token_family_id == auth_sess.token_family_id, AuthSession.revoked_at.is_(None))
        ).all()
        for fs in family_sessions:
            fs.revoked_at = now
        write_audit_log(
            session,
            "auth.refresh_reuse",
            "session",
            str(auth_sess.session_id),
            actor_user_id=auth_sess.user_id,
            outcome="revoked_family",
            ip_prefix=ip_prefix,
        )
        raise AuthenticationError("Refresh token has already been rotated or revoked.")

    if auth_sess.expires_at <= now:
        auth_sess.revoked_at = now
        raise AuthenticationError("Refresh token expired.")

    user = session.get(User, auth_sess.user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("User account inactive or unavailable.")

    auth_sess.revoked_at = now
    tokens = create_auth_session_tokens(
        session,
        user,
        ip_prefix=ip_prefix,
        family_id=auth_sess.token_family_id,
    )
    write_audit_log(session, "auth.refresh", "session", tokens["session_id"], actor_user_id=user.user_id, ip_prefix=ip_prefix)
    return user, tokens


def revoke_session_by_id(session: Session, session_id: uuid.UUID, user_id: uuid.UUID) -> bool:
    auth_sess = session.get(AuthSession, session_id)
    if auth_sess is None or auth_sess.user_id != user_id:
        return False
    if auth_sess.revoked_at is None:
        auth_sess.revoked_at = utc_now()
    write_audit_log(session, "auth.logout", "session", str(session_id), actor_user_id=user_id)
    return True


def change_user_password(
    session: Session,
    user_id: uuid.UUID,
    current_password: str,
    new_password: str,
) -> None:
    user = session.get(User, user_id)
    if user is None:
        raise ValueError("User not found.")
    ok, _ = verify_password(current_password, user.password_hash)
    if not ok:
        raise AuthenticationError("Current password is incorrect.")
    user.password_hash = hash_password(new_password)
    now = utc_now()
    # Revoke all existing sessions cleanly on password rotation
    for sess in session.scalars(select(AuthSession).where(AuthSession.user_id == user_id, AuthSession.revoked_at.is_(None))).all():
        sess.revoked_at = now
    write_audit_log(session, "user.password_change", "user", str(user_id), actor_user_id=user_id)


# ---------------------------------------------------------------------------
# Songs, Assets, Storage Quota & Per-User SHA-256 Duplicate Detection
# ---------------------------------------------------------------------------

def get_user_storage_usage_bytes(session: Session, owner_id: uuid.UUID) -> int:
    total = session.scalar(
        select(func.coalesce(func.sum(AudioAsset.file_size_bytes), 0)).where(AudioAsset.owner_id == owner_id)
    )
    rep_total = session.scalar(
        select(func.coalesce(func.sum(GeneratedReport.file_size_bytes), 0)).where(GeneratedReport.owner_id == owner_id)
    )
    return int(total or 0) + int(rep_total or 0)


def find_user_song_by_sha256(session: Session, owner_id: uuid.UUID, sha256_hex: str) -> Optional[Song]:
    """Strictly scoped to owner_id: never exposes another user's uploads."""
    return session.scalar(select(Song).where(Song.owner_id == owner_id, Song.sha256 == sha256_hex))


def create_song_record(
    session: Session,
    owner_id: uuid.UUID,
    title: str,
    original_filename: str,
    audio_format: str,
    mime_type: str,
    duration_sec: float,
    sample_rate: int,
    channels: int,
    bit_depth: Optional[int],
    codec: Optional[str],
    decoder_used: str,
    file_size_bytes: int,
    sha256_hex: str,
    storage_key: str,
    rights_confirmed: bool,
    tags: Optional[list[str]] = None,
) -> tuple[Song, AudioAsset]:
    song = Song(
        owner_id=owner_id,
        title=title[:255],
        original_filename=original_filename[:255],
        format=audio_format[:16],
        mime_type=mime_type[:64],
        duration_sec=float(duration_sec),
        sample_rate=int(sample_rate),
        channels=int(channels),
        bit_depth=bit_depth,
        codec=codec,
        decoder_used=decoder_used[:64],
        file_size_bytes=int(file_size_bytes),
        sha256=sha256_hex,
        tags=list(tags or []),
        rights_confirmed=bool(rights_confirmed),
        analysis_status="uploaded",
    )
    session.add(song)
    session.flush()

    asset = AudioAsset(
        song_id=song.song_id,
        owner_id=owner_id,
        asset_kind="original",
        storage_backend=get_config().storage_backend,
        storage_key=storage_key,
        format=audio_format[:16],
        mime_type=mime_type[:64],
        file_size_bytes=int(file_size_bytes),
        sha256=sha256_hex,
    )
    session.add(asset)
    write_audit_log(session, "song.upload", "song", str(song.song_id), actor_user_id=owner_id, details={"format": audio_format})
    return song, asset


def list_owned_songs(
    session: Session,
    owner_id: uuid.UUID,
    query: str = "",
    audio_format: str = "",
    tag: str = "",
    sort_by: str = "created_at",
    sort_dir: str = "desc",
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Song], int]:
    stmt = select(Song).where(Song.owner_id == owner_id)
    if query:
        q_like = f"%{query.strip()}%"
        stmt = stmt.where(or_(Song.title.ilike(q_like), Song.original_filename.ilike(q_like)))
    if audio_format:
        stmt = stmt.where(Song.format == audio_format.strip().lower())
    if tag:
        stmt = stmt.where(Song.tags.contains([tag.strip()]))

    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0

    col_map = {
        "created_at": Song.created_at,
        "title": Song.title,
        "duration_sec": Song.duration_sec,
        "file_size_bytes": Song.file_size_bytes,
    }
    sort_col = col_map.get(sort_by, Song.created_at)
    stmt = stmt.order_by(sort_col.asc() if sort_dir == "asc" else desc(sort_col))
    rows = list(session.scalars(stmt.limit(min(limit, 100)).offset(max(offset, 0))).all())
    return rows, int(total)


def get_owned_song(session: Session, owner_id: uuid.UUID, song_id: uuid.UUID) -> Optional[Song]:
    song = session.get(Song, song_id)
    if song is None or song.owner_id != owner_id:
        return None
    return song


def get_owned_song_asset(
    session: Session, owner_id: uuid.UUID, song_id: uuid.UUID, kind: str = "original"
) -> Optional[AudioAsset]:
    return session.scalar(
        select(AudioAsset).where(
            AudioAsset.song_id == song_id,
            AudioAsset.owner_id == owner_id,
            AudioAsset.asset_kind == kind,
        )
    )


# ---------------------------------------------------------------------------
# Jobs, Batches & Full Normalized Analysis Persistence
# ---------------------------------------------------------------------------

def create_analysis_job_record(
    session: Session,
    owner_id: uuid.UUID,
    song_id: uuid.UUID,
    execution_profile: str,
    requested_modules: dict[str, Any],
    options_snapshot: dict[str, Any],
    batch_id: Optional[uuid.UUID] = None,
) -> AnalysisJob:
    job = AnalysisJob(
        song_id=song_id,
        owner_id=owner_id,
        batch_id=batch_id,
        execution_profile=execution_profile,
        status="queued",
        current_stage="queued",
        progress_pct=0,
        requested_modules=requested_modules,
        options_snapshot=options_snapshot,
    )
    session.add(job)
    song = session.get(Song, song_id)
    if song is not None:
        song.analysis_status = "queued"
    session.flush()
    write_audit_log(session, "analysis.submit", "analysis_job", str(job.job_id), actor_user_id=owner_id)
    return job


def persist_completed_analysis_run(
    session: Session,
    job: AnalysisJob,
    report: AnalysisReport,
    stem_storage_keys: Optional[dict[str, tuple[str, str, int]]] = None,
    processing_duration_sec: float = 0.0,
) -> AnalysisRun:
    """Persist AnalysisRun plus normalized Module/Provenance/Raag/Transcript/Wellness rows."""
    module_objects = {
        "signal": report.signal,
        "rhythm": report.rhythm,
        "pitch": report.pitch,
        "quality": report.quality,
        "mood": report.mood,
        "genre": report.genre,
        "instruments": report.instruments,
        "recommendations": report.recommendations,
        "embeddings": report.embeddings,
        "source_separation": report.source_separation,
        "vocal_intelligence": report.vocal_intelligence,
        "autotune": report.autotune,
        "raag_intelligence": report.raag_intelligence,
        "lyrics_transcription": report.lyrics_transcription,
        "language_detection": report.language_detection,
        "lyrics_translation": report.lyrics_translation,
        "lyrical_sentiment": report.lyrical_sentiment,
        "lyrical_themes": report.lyrical_themes,
        "wellness_intelligence": report.wellness_intelligence,
    }

    completed_mods, failed_mods, disabled_mods = [], [], []
    for name, obj in module_objects.items():
        st = getattr(obj, "status", ModuleStatus.COMPLETED)
        st_val = st.value if hasattr(st, "value") else str(st)
        if st_val in {"completed", "partial"}:
            completed_mods.append(name)
        elif st_val == "failed":
            failed_mods.append(name)
        else:
            disabled_mods.append(name)

    run = AnalysisRun(
        job_id=job.job_id,
        song_id=job.song_id,
        owner_id=job.owner_id,
        schema_version=report.pipeline_version,
        execution_profile=report.execution_profile,
        requested_modules=list(job.requested_modules.keys()),
        completed_modules=completed_mods,
        failed_modules=failed_mods,
        disabled_modules=disabled_mods,
        processing_duration_sec=round(float(processing_duration_sec), 3),
        uncertainty_notes=list(report.warnings),
        limitations=list(report.wellness_intelligence.limitations[:4]),
        report_payload=report.model_dump(mode="json"),
    )
    session.add(run)
    session.flush()

    for name, obj in module_objects.items():
        dump = obj.model_dump(mode="json")
        st = getattr(obj, "status", ModuleStatus.COMPLETED)
        session.add(
            ModuleAnalysisResult(
                run_id=run.run_id,
                song_id=job.song_id,
                module_name=name,
                status=st.value if hasattr(st, "value") else str(st),
                display_status=str(getattr(obj, "display_status", st.value if hasattr(st, "value") else str(st)))[:128],
                score_type=str(dump.get("score_type"))[:96] if dump.get("score_type") else None,
                payload=dump,
                limitations=list(dump.get("limitations", []))[:10],
            )
        )
        m_name = dump.get("model_name") or dump.get("f0_method") or dump.get("method")
        if m_name:
            session.add(
                ModelProvenance(
                    run_id=run.run_id,
                    module_name=name,
                    model_name=str(m_name)[:192],
                    model_version=str(dump.get("model_version") or dump.get("method_version") or "")[:96],
                    license_tag=str(dump.get("model_license") or "")[:128],
                    parameters=job.options_snapshot,
                    device_used=str(dump.get("device_used") or report.model_telemetry.get("device_used") or "cpu")[:32],
                    inference_time_sec=float(dump.get("inference_time_sec") or 0.0),
                )
            )

    # Stems
    if stem_storage_keys:
        for s_name, s_info in report.source_separation.stems.items():
            asset_id = None
            if s_name in stem_storage_keys:
                s_key, s_sha, s_bytes = stem_storage_keys[s_name]
                asset = AudioAsset(
                    song_id=job.song_id,
                    owner_id=job.owner_id,
                    asset_kind=f"stem_{s_name}",
                    storage_backend=get_config().storage_backend,
                    storage_key=s_key,
                    format="wav",
                    mime_type="audio/wav",
                    file_size_bytes=s_bytes,
                    sha256=s_sha,
                )
                session.add(asset)
                session.flush()
                asset_id = asset.asset_id
            session.add(
                VocalStem(
                    song_id=job.song_id,
                    run_id=run.run_id,
                    asset_id=asset_id,
                    stem_name=s_name,
                    sample_rate=s_info.sample_rate,
                    channels=s_info.channels,
                    duration_sec=s_info.duration_sec,
                    rms_dbfs=s_info.rms_dbfs,
                    peak_dbfs=s_info.peak_dbfs,
                    model_version=report.source_separation.model_version,
                )
            )

    # Raag candidates + segments
    raag = report.raag_intelligence
    cands = []
    if raag.primary_candidate is not None:
        cands.append((True, 1, raag.primary_candidate))
    for idx, alt in enumerate(raag.alternative_candidates, start=2):
        cands.append((False, idx, alt))
    for is_pri, rank_i, cand in cands:
        session.add(
            RaagCandidateRecord(
                run_id=run.run_id,
                song_id=job.song_id,
                raag_id=cand.raag_id,
                raag_name=cand.name_en,
                tradition=cand.tradition,
                rank_order=rank_i,
                score=cand.score,
                score_type=cand.score_type,
                tonic_hz=raag.tonic.estimated_tonic_hz,
                tonic_reliability=raag.tonic.reliability_score,
                is_primary=is_pri,
                evidence=cand.supporting_evidence,
            )
        )
    for seg in raag.segments:
        session.add(
            RaagSegmentRecord(
                run_id=run.run_id,
                song_id=job.song_id,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                primary_raag_id=seg.primary_raag_id,
                primary_candidate=seg.primary_candidate,
                tradition=seg.tradition,
                score=float(seg.score or 0.0),
                status=seg.status,
                uncertainty_note=seg.uncertainty_note,
                evidence={"supporting_evidence": seg.supporting_evidence, "alternatives": list(seg.alternative_candidates)},
            )
        )

    # Transcription + initial revision
    lyr = report.lyrics_transcription
    if lyr.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL} or lyr.active_segments:
        q_ind = lyr.quality_indicators or {}
        tr_row = Transcription(
            song_id=job.song_id,
            run_id=run.run_id,
            owner_id=job.owner_id,
            model_name=lyr.model_name,
            model_version=lyr.model_version,
            source_used=lyr.source_used,
            requested_language=lyr.requested_language,
            detected_language=lyr.detected_language,
            language_selection_mode=str(q_ind.get("language_selection_mode", "automatic_detected")),
            machine_segments=[s.model_dump(mode="json") for s in lyr.machine_segments],
            active_segments=[s.model_dump(mode="json") for s in lyr.active_segments],
            machine_full_text=lyr.machine_full_text,
            active_full_text=lyr.active_full_text,
            has_user_edits=lyr.has_user_edits,
            is_gujarati_experimental=(lyr.detected_language == "gu" or lyr.requested_language == "gu"),
        )
        session.add(tr_row)
        session.flush()
        session.add(
            TranscriptionRevision(
                transcription_id=tr_row.transcription_id,
                edited_by=job.owner_id,
                revision_number=1,
                action="initial_machine",
                segments_snapshot=tr_row.active_segments,
                full_text_snapshot=tr_row.active_full_text,
            )
        )

    # Wellness persistence
    well = report.wellness_intelligence
    session.add(
        WellnessResultRecord(
            run_id=run.run_id,
            song_id=job.song_id,
            status=well.status.value,
            method_version=well.method_version,
            disclaimer=well.disclaimer,
            evidence_categories_present=well.evidence_categories_present,
            research_reference_ids=well.research_reference_ids,
            listening_contexts=[c.model_dump(mode="json") for c in well.listening_contexts],
            raag_associations=[r.model_dump(mode="json") for r in well.raag_associations],
            limitations=well.limitations,
            payload=well.model_dump(mode="json"),
        )
    )

    song = session.get(Song, job.song_id)
    if song is not None:
        song.analysis_status = "partially_completed" if failed_mods else "completed"
    job.status = "partially_completed" if failed_mods else "completed"
    job.current_stage = "completed"
    job.progress_pct = 100
    job.completed_at = utc_now()
    session.flush()
    return run


# ---------------------------------------------------------------------------
# Transcriptions Revisions, Playlists & Preferences, Reports, Admin
# ---------------------------------------------------------------------------

def edit_transcription_with_revision(
    session: Session,
    owner_id: uuid.UUID,
    song_id: uuid.UUID,
    new_segments: list[dict[str, Any]],
) -> Transcription:
    tr = session.scalar(
        select(Transcription)
        .where(Transcription.song_id == song_id, Transcription.owner_id == owner_id)
        .order_by(desc(Transcription.created_at))
    )
    if tr is None:
        raise ValueError("No transcription found for this track.")

    full_txt = "\n".join(str(s.get("text", "")).strip() for s in new_segments if str(s.get("text", "")).strip())
    tr.active_segments = new_segments
    tr.active_full_text = full_txt
    tr.has_user_edits = True
    max_rev = session.scalar(
        select(func.coalesce(func.max(TranscriptionRevision.revision_number), 0)).where(
            TranscriptionRevision.transcription_id == tr.transcription_id
        )
    )
    session.add(
        TranscriptionRevision(
            transcription_id=tr.transcription_id,
            edited_by=owner_id,
            revision_number=int(max_rev or 0) + 1,
            action="user_edit",
            segments_snapshot=new_segments,
            full_text_snapshot=full_txt,
        )
    )
    for trans_rec in session.scalars(
        select(TranslationResultRecord).where(TranslationResultRecord.transcription_id == tr.transcription_id)
    ).all():
        trans_rec.is_stale = True
    write_audit_log(session, "transcription.edit", "transcription", str(tr.transcription_id), actor_user_id=owner_id)
    return tr


def restore_transcription_machine_version(
    session: Session,
    owner_id: uuid.UUID,
    song_id: uuid.UUID,
) -> Transcription:
    tr = session.scalar(
        select(Transcription)
        .where(Transcription.song_id == song_id, Transcription.owner_id == owner_id)
        .order_by(desc(Transcription.created_at))
    )
    if tr is None:
        raise ValueError("No transcription found for this track.")

    tr.active_segments = list(tr.machine_segments)
    tr.active_full_text = tr.machine_full_text
    tr.has_user_edits = False
    max_rev = session.scalar(
        select(func.coalesce(func.max(TranscriptionRevision.revision_number), 0)).where(
            TranscriptionRevision.transcription_id == tr.transcription_id
        )
    )
    session.add(
        TranscriptionRevision(
            transcription_id=tr.transcription_id,
            edited_by=owner_id,
            revision_number=int(max_rev or 0) + 1,
            action="restore_machine",
            segments_snapshot=tr.active_segments,
            full_text_snapshot=tr.active_full_text,
        )
    )
    for trans_rec in session.scalars(
        select(TranslationResultRecord).where(TranslationResultRecord.transcription_id == tr.transcription_id)
    ).all():
        trans_rec.is_stale = True
    write_audit_log(session, "transcription.restore", "transcription", str(tr.transcription_id), actor_user_id=owner_id)
    return tr


def upsert_listening_preferences(
    session: Session,
    user_id: uuid.UUID,
    updates: dict[str, Any],
) -> UserListeningPreference:
    pref = session.scalar(select(UserListeningPreference).where(UserListeningPreference.user_id == user_id))
    if pref is None:
        pref = UserListeningPreference(user_id=user_id)
        session.add(pref)
    allowed = {
        "preferred_context",
        "preferred_language",
        "vocal_instrumental_pref",
        "preferred_energy",
        "tempo_min_bpm",
        "tempo_max_bpm",
        "preferred_tradition",
        "preferred_genre",
        "use_lyrics_influence",
    }
    for k, v in updates.items():
        if k in allowed:
            setattr(pref, k, v)
    session.flush()
    return pref


def get_admin_operational_stats(session: Session) -> dict[str, Any]:
    total_users = int(session.scalar(select(func.count(User.user_id))) or 0)
    active_users = int(session.scalar(select(func.count(User.user_id)).where(User.is_active.is_(True))) or 0)
    total_songs = int(session.scalar(select(func.count(Song.song_id))) or 0)
    total_storage_bytes = int(
        (session.scalar(select(func.coalesce(func.sum(AudioAsset.file_size_bytes), 0))) or 0)
        + (session.scalar(select(func.coalesce(func.sum(GeneratedReport.file_size_bytes), 0))) or 0)
    )
    job_counts = dict(
        session.execute(select(AnalysisJob.status, func.count(AnalysisJob.job_id)).group_by(AnalysisJob.status)).all()
    )
    avg_proc = session.scalar(select(func.avg(AnalysisRun.processing_duration_sec)))
    return {
        "total_users": total_users,
        "active_users": active_users,
        "suspended_users": total_users - active_users,
        "total_songs": total_songs,
        "total_storage_bytes": total_storage_bytes,
        "jobs": {
            "queued": int(job_counts.get("queued", 0)),
            "running": int(job_counts.get("running", 0)),
            "completed": int(job_counts.get("completed", 0)),
            "partially_completed": int(job_counts.get("partially_completed", 0)),
            "failed": int(job_counts.get("failed", 0)),
            "cancelled": int(job_counts.get("cancelled", 0)),
        },
        "mean_processing_duration_sec": round(float(avg_proc), 3) if avg_proc is not None else None,
    }
