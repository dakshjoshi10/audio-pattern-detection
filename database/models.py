"""Normalized PostgreSQL ORM models for Phase 8 Full-Platform Infrastructure."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.base import Base, new_uuid, utc_now


class Role(Base):
    __tablename__ = "roles"

    role_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False, default="")
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="standard_user")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    preferred_ui_language: Mapped[str] = mapped_column(String(8), nullable=False, default="en")
    storage_quota_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=524288000)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    user_roles: Mapped[list["UserRole"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    auth_sessions: Mapped[list["AuthSession"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    songs: Mapped[list["Song"]] = relationship(back_populates="owner", cascade="all, delete-orphan")
    playlists: Mapped[list["Playlist"]] = relationship(back_populates="owner", cascade="all, delete-orphan")
    listening_preferences: Mapped[Optional["UserListeningPreference"]] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )


class UserRole(Base):
    __tablename__ = "user_roles"
    __table_args__ = (UniqueConstraint("user_id", "role_id", name="uq_user_roles_user_role"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False)
    role_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("roles.role_id", ondelete="CASCADE"), nullable=False)
    assigned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    user: Mapped["User"] = relationship(back_populates="user_roles")
    role_obj: Mapped["Role"] = relationship()


class AuthSession(Base):
    __tablename__ = "auth_sessions"

    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    refresh_token_hash: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    token_family_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, default=new_uuid, index=True)
    issued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    user_agent_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    ip_prefix: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    user: Mapped["User"] = relationship(back_populates="auth_sessions")


class Song(Base):
    __tablename__ = "songs"
    __table_args__ = (
        Index("ix_songs_owner_sha256", "owner_id", "sha256"),
        Index("ix_songs_owner_created", "owner_id", "created_at"),
    )

    song_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    format: Mapped[str] = mapped_column(String(16), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    duration_sec: Mapped[float] = mapped_column(Double, nullable=False)
    sample_rate: Mapped[int] = mapped_column(Integer, nullable=False)
    channels: Mapped[int] = mapped_column(Integer, nullable=False)
    bit_depth: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    codec: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    decoder_used: Mapped[str] = mapped_column(String(64), nullable=False, default="soundfile")
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    tags: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    rights_confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    analysis_status: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded")
    retention_state: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    owner: Mapped["User"] = relationship(back_populates="songs")
    assets: Mapped[list["AudioAsset"]] = relationship(back_populates="song", cascade="all, delete-orphan")
    jobs: Mapped[list["AnalysisJob"]] = relationship(back_populates="song", cascade="all, delete-orphan")
    runs: Mapped[list["AnalysisRun"]] = relationship(back_populates="song", cascade="all, delete-orphan")
    stems: Mapped[list["VocalStem"]] = relationship(back_populates="song", cascade="all, delete-orphan")
    transcriptions: Mapped[list["Transcription"]] = relationship(back_populates="song", cascade="all, delete-orphan")


class AudioAsset(Base):
    __tablename__ = "audio_assets"
    __table_args__ = (Index("ix_audio_assets_song_kind", "song_id", "asset_kind"),)

    asset_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    asset_kind: Mapped[str] = mapped_column(String(32), nullable=False, default="original")
    storage_backend: Mapped[str] = mapped_column(String(32), nullable=False, default="local")
    storage_key: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    format: Mapped[str] = mapped_column(String(16), nullable=False, default="wav")
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False, default="audio/wav")
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    song: Mapped["Song"] = relationship(back_populates="assets")


class BatchJob(Base):
    __tablename__ = "batch_jobs"

    batch_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="Batch Analysis")
    total_tracks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    requested_modules: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    jobs: Mapped[list["AnalysisJob"]] = relationship(back_populates="batch")


class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"
    __table_args__ = (
        Index("ix_analysis_jobs_owner_status", "owner_id", "status"),
        Index("ix_analysis_jobs_song_created", "song_id", "created_at"),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    batch_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("batch_jobs.batch_id", ondelete="SET NULL"), nullable=True, index=True
    )
    celery_task_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    execution_profile: Mapped[str] = mapped_column(String(32), nullable=False, default="cloud_lightweight")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    current_stage: Mapped[str] = mapped_column(String(64), nullable=False, default="queued")
    progress_pct: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=0)
    requested_modules: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    options_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    error_code: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    sanitized_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    song: Mapped["Song"] = relationship(back_populates="jobs")
    batch: Mapped[Optional["BatchJob"]] = relationship(back_populates="jobs")
    run: Mapped[Optional["AnalysisRun"]] = relationship(back_populates="job", uselist=False, cascade="all, delete-orphan")


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"

    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_jobs.job_id", ondelete="CASCADE"), unique=True, nullable=False
    )
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    schema_version: Mapped[str] = mapped_column(String(64), nullable=False)
    execution_profile: Mapped[str] = mapped_column(String(32), nullable=False)
    requested_modules: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    completed_modules: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    failed_modules: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    disabled_modules: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    processing_duration_sec: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    uncertainty_notes: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    limitations: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    report_payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    job: Mapped["AnalysisJob"] = relationship(back_populates="run")
    song: Mapped["Song"] = relationship(back_populates="runs")
    module_results: Mapped[list["ModuleAnalysisResult"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    provenance_items: Mapped[list["ModelProvenance"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    raag_candidates: Mapped[list["RaagCandidateRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    raag_segments: Mapped[list["RaagSegmentRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    wellness_records: Mapped[list["WellnessResultRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")


class ModuleAnalysisResult(Base):
    __tablename__ = "module_analysis_results"
    __table_args__ = (Index("ix_mod_res_run_name", "run_id", "module_name"),)

    result_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.run_id", ondelete="CASCADE"), nullable=False, index=True
    )
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    module_name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    display_status: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    score_type: Mapped[Optional[str]] = mapped_column(String(96), nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    limitations: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    run: Mapped["AnalysisRun"] = relationship(back_populates="module_results")


class ModelProvenance(Base):
    __tablename__ = "model_provenance"

    provenance_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.run_id", ondelete="CASCADE"), nullable=False, index=True
    )
    module_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(192), nullable=False)
    model_version: Mapped[str] = mapped_column(String(96), nullable=False, default="")
    license_tag: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    parameters: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    device_used: Mapped[str] = mapped_column(String(32), nullable=False, default="cpu")
    inference_time_sec: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    run: Mapped["AnalysisRun"] = relationship(back_populates="provenance_items")


class VocalStem(Base):
    __tablename__ = "vocal_stems"

    stem_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    run_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.run_id", ondelete="SET NULL"), nullable=True
    )
    asset_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("audio_assets.asset_id", ondelete="SET NULL"), nullable=True
    )
    stem_name: Mapped[str] = mapped_column(String(32), nullable=False)
    sample_rate: Mapped[int] = mapped_column(Integer, nullable=False, default=44100)
    channels: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    duration_sec: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    rms_dbfs: Mapped[float] = mapped_column(Double, nullable=False, default=-120.0)
    peak_dbfs: Mapped[float] = mapped_column(Double, nullable=False, default=-120.0)
    model_version: Mapped[str] = mapped_column(String(96), nullable=False, default="HDemucs")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    song: Mapped["Song"] = relationship(back_populates="stems")


class RaagCandidateRecord(Base):
    __tablename__ = "raag_candidates"

    candidate_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.run_id", ondelete="CASCADE"), nullable=False, index=True
    )
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    raag_id: Mapped[str] = mapped_column(String(64), nullable=False)
    raag_name: Mapped[str] = mapped_column(String(128), nullable=False)
    tradition: Mapped[str] = mapped_column(String(32), nullable=False)
    rank_order: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=1)
    score: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    score_type: Mapped[str] = mapped_column(String(96), nullable=False, default="uncalibrated_reference_matching_score")
    tonic_hz: Mapped[Optional[float]] = mapped_column(Double, nullable=True)
    tonic_reliability: Mapped[Optional[float]] = mapped_column(Double, nullable=True)
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    evidence: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)

    run: Mapped["AnalysisRun"] = relationship(back_populates="raag_candidates")


class RaagSegmentRecord(Base):
    __tablename__ = "raag_segments"

    segment_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.run_id", ondelete="CASCADE"), nullable=False, index=True
    )
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    start_sec: Mapped[float] = mapped_column(Double, nullable=False)
    end_sec: Mapped[float] = mapped_column(Double, nullable=False)
    primary_raag_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    primary_candidate: Mapped[str] = mapped_column(String(128), nullable=False, default="Unknown")
    tradition: Mapped[str] = mapped_column(String(32), nullable=False, default="Unknown")
    score: Mapped[float] = mapped_column(Double, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(String(64), nullable=False, default="uncertain")
    uncertainty_note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidence: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)

    run: Mapped["AnalysisRun"] = relationship(back_populates="raag_segments")


class Transcription(Base):
    __tablename__ = "transcriptions"

    transcription_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    run_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.run_id", ondelete="SET NULL"), nullable=True
    )
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(String(160), nullable=False, default="Systran/faster-whisper-base")
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="base")
    source_used: Mapped[str] = mapped_column(String(64), nullable=False, default="original_mix")
    requested_language: Mapped[str] = mapped_column(String(16), nullable=False, default="auto")
    detected_language: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    language_selection_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="automatic_detected")
    machine_segments: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    active_segments: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    machine_full_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    active_full_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    has_user_edits: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_gujarati_experimental: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    song: Mapped["Song"] = relationship(back_populates="transcriptions")
    revisions: Mapped[list["TranscriptionRevision"]] = relationship(
        back_populates="transcription", cascade="all, delete-orphan", order_by="TranscriptionRevision.revision_number"
    )
    translations: Mapped[list["TranslationResultRecord"]] = relationship(
        back_populates="transcription", cascade="all, delete-orphan"
    )


class TranscriptionRevision(Base):
    __tablename__ = "transcription_revisions"

    revision_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    transcription_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("transcriptions.transcription_id", ondelete="CASCADE"), nullable=False, index=True
    )
    edited_by: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True
    )
    revision_number: Mapped[int] = mapped_column(Integer, nullable=False)
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    segments_snapshot: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    full_text_snapshot: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    transcription: Mapped["Transcription"] = relationship(back_populates="revisions")


class TranslationResultRecord(Base):
    __tablename__ = "translation_results"

    translation_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    transcription_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("transcriptions.transcription_id", ondelete="CASCADE"), nullable=False, index=True
    )
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(String(160), nullable=False)
    license_tag: Mapped[str] = mapped_column(String(64), nullable=False, default="CC-BY-NC-4.0")
    source_language: Mapped[str] = mapped_column(String(16), nullable=False)
    target_language: Mapped[str] = mapped_column(String(16), nullable=False)
    used_pivot: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_stale: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    translated_full_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    segments: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    limitations: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    transcription: Mapped["Transcription"] = relationship(back_populates="translations")


class WellnessResultRecord(Base):
    __tablename__ = "wellness_analysis_results"

    wellness_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.run_id", ondelete="CASCADE"), nullable=False, index=True
    )
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    method_version: Mapped[str] = mapped_column(String(64), nullable=False)
    disclaimer: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_categories_present: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    research_reference_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    listening_contexts: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    raag_associations: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    limitations: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    run: Mapped["AnalysisRun"] = relationship(back_populates="wellness_records")


class UserListeningPreference(Base):
    __tablename__ = "listening_preferences"

    pref_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), unique=True, nullable=False
    )
    preferred_context: Mapped[str] = mapped_column(String(64), nullable=False, default="Relaxation")
    preferred_language: Mapped[str] = mapped_column(String(16), nullable=False, default="any")
    vocal_instrumental_pref: Mapped[str] = mapped_column(String(32), nullable=False, default="any")
    preferred_energy: Mapped[str] = mapped_column(String(32), nullable=False, default="any")
    tempo_min_bpm: Mapped[Optional[float]] = mapped_column(Double, nullable=True)
    tempo_max_bpm: Mapped[Optional[float]] = mapped_column(Double, nullable=True)
    preferred_tradition: Mapped[str] = mapped_column(String(32), nullable=False, default="any")
    preferred_genre: Mapped[str] = mapped_column(String(64), nullable=False, default="any")
    use_lyrics_influence: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    user: Mapped["User"] = relationship(back_populates="listening_preferences")


class Playlist(Base):
    __tablename__ = "playlists"

    playlist_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    collection_type: Mapped[str] = mapped_column(String(64), nullable=False, default="manual")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    owner: Mapped["User"] = relationship(back_populates="playlists")
    items: Mapped[list["PlaylistItem"]] = relationship(
        back_populates="playlist", cascade="all, delete-orphan", order_by="PlaylistItem.position"
    )


class PlaylistItem(Base):
    __tablename__ = "playlist_items"
    __table_args__ = (UniqueConstraint("playlist_id", "song_id", name="uq_playlist_song"),)

    item_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    playlist_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("playlists.playlist_id", ondelete="CASCADE"), nullable=False, index=True
    )
    song_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=False, index=True
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    playlist: Mapped["Playlist"] = relationship(back_populates="items")
    song: Mapped["Song"] = relationship()


class GeneratedReport(Base):
    __tablename__ = "generated_reports"

    report_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    song_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("songs.song_id", ondelete="CASCADE"), nullable=True, index=True
    )
    batch_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("batch_jobs.batch_id", ondelete="SET NULL"), nullable=True
    )
    run_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analysis_runs.run_id", ondelete="SET NULL"), nullable=True
    )
    format: Mapped[str] = mapped_column(String(16), nullable=False)
    ui_language: Mapped[str] = mapped_column(String(8), nullable=False, default="en")
    included_sections: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    include_lyrics: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    include_research: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    storage_key: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (Index("ix_audit_logs_created", "created_at"),)

    log_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=new_uuid)
    actor_user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True, index=True
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[str] = mapped_column(String(96), nullable=False, default="")
    outcome: Mapped[str] = mapped_column(String(32), nullable=False, default="success")
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    ip_prefix: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
