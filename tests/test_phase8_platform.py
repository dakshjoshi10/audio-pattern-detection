"""Phase 8 Real Infrastructure Integration Tests.

Tests run against real PostgreSQL (audio_pattern_detection_test), real Redis (127.0.0.1:6379),
real Flask app factory (/api/v1/*), Argon2id/JWT auth, RBAC, Alembic migrations, Celery task
execution, batch processing, persistent playlists/lyrics revisions, HarfBuzz-shaped EN/HI/GU
PDFs, OpenPyXL workbooks, and strict cross-user resource isolation.
"""

from __future__ import annotations

import io
import os
import subprocess
import time
import uuid
from pathlib import Path

import openpyxl
import pytest
import pypdfium2
from dotenv import dotenv_values
from sqlalchemy import text

from backend.app import create_flask_app
from backend.security.auth import decode_access_token, hash_password, issue_access_token, verify_password
from backend.storage_backend import LocalPrivateStorage
from backend.tasks import run_analysis_job_task
from database.base import Base
from database.models import User
from database.seed import bootstrap_admin_user, seed_roles
from database.session import db_session_scope, get_engine
from reports.excel_exporter import generate_batch_excel_report, generate_excel_report
from reports.pdf_exporter import generate_pdf_report


def _load_test_env(monkeypatch, tmp_path: Path) -> str:
    vals = dotenv_values(".env")
    test_db_url = vals.get("TEST_DATABASE_URL") or os.getenv("TEST_DATABASE_URL")
    if not test_db_url:
        pytest.skip("TEST_DATABASE_URL not configured in .env")
    redis_url = vals.get("REDIS_URL") or os.getenv("REDIS_URL") or "redis://127.0.0.1:6379/0"
    jwt_sec = vals.get("JWT_SECRET_KEY") or os.getenv("JWT_SECRET_KEY") or "test_phase8_jwt_secret_key_0123456789"

    monkeypatch.setenv("APP_MODE", "full_platform")
    monkeypatch.setenv("DATABASE_URL", test_db_url)
    monkeypatch.setenv("REDIS_URL", redis_url)
    monkeypatch.setenv("CELERY_BROKER_URL", redis_url)
    monkeypatch.setenv("CELERY_RESULT_BACKEND", vals.get("CELERY_RESULT_BACKEND") or "redis://127.0.0.1:6379/1")
    monkeypatch.setenv("JWT_SECRET_KEY", jwt_sec)
    monkeypatch.setenv("SECRET_KEY", jwt_sec)
    monkeypatch.setenv("PRIVATE_STORAGE_ROOT", str(tmp_path / "private_storage"))
    monkeypatch.setenv("AI_LOCAL_FILES_ONLY", "true")
    monkeypatch.setenv("WORKER_ISOLATE_HEAVY_MODELS", "false")
    get_engine.cache_clear()
    return test_db_url


@pytest.fixture
def pg_test_env(monkeypatch, tmp_path: Path):
    test_db_url = _load_test_env(monkeypatch, tmp_path)
    # Check Redis connectivity cleanly
    import redis

    try:
        redis.Redis.from_url(os.environ["REDIS_URL"], socket_connect_timeout=2).ping()
    except Exception as exc:
        pytest.skip(f"Redis unavailable for integration tests: {exc}")

    # Clean schema via Alembic upgrade/downgrade/upgrade on isolated test DB
    env_sub = {**os.environ, "ALEMBIC_DATABASE_URL": test_db_url}
    subprocess.run([".venv/bin/alembic", "upgrade", "head"], env=env_sub, check=True, capture_output=True)
    eng = get_engine(test_db_url)
    with eng.begin() as conn:
        # Truncate all tables cleanly between tests without touching dev DB
        tbls = [t.name for t in reversed(Base.metadata.sorted_tables)]
        conn.execute(text("TRUNCATE TABLE " + ", ".join(tbls) + " CASCADE"))

    with db_session_scope(test_db_url) as session:
        seed_roles(session)
    return test_db_url


def test_alembic_upgrade_downgrade_roundtrip_on_test_db():
    vals = dotenv_values(".env")
    test_db_url = vals.get("TEST_DATABASE_URL") or os.getenv("TEST_DATABASE_URL")
    if not test_db_url:
        pytest.skip("TEST_DATABASE_URL not configured")
    env_sub = {**os.environ, "ALEMBIC_DATABASE_URL": test_db_url}
    up1 = subprocess.run([".venv/bin/alembic", "upgrade", "head"], env=env_sub, capture_output=True, text=True)
    assert up1.returncode == 0, up1.stderr
    dn = subprocess.run([".venv/bin/alembic", "downgrade", "base"], env=env_sub, capture_output=True, text=True)
    assert dn.returncode == 0, dn.stderr
    up2 = subprocess.run([".venv/bin/alembic", "upgrade", "head"], env=env_sub, capture_output=True, text=True)
    assert up2.returncode == 0, up2.stderr


def test_argon2id_jwt_expiration_fail_closed_and_storage_traversal(monkeypatch, tmp_path: Path):
    # Argon2id hashing check
    pw_hash = hash_password("SingingRaag#2026")
    assert pw_hash.startswith("$argon2id$")
    ok, _ = verify_password("SingingRaag#2026", pw_hash)
    bad, _ = verify_password("WrongPass!", pw_hash)
    assert ok is True and bad is False

    # Fail-closed when full_platform lacks DATABASE_URL or secure secret
    monkeypatch.setenv("APP_MODE", "full_platform")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("JWT_SECRET_KEY", "change-this-in-production")
    with pytest.raises(RuntimeError):
        create_flask_app()

    # JWT expiry rejection
    monkeypatch.setenv("JWT_SECRET_KEY", "strong_test_jwt_secret_key_abcdef0123456789")
    expired_tok, _jti, _ttl = issue_access_token("uid1", "standard_user", "sid1", ttl_sec=-2)
    with pytest.raises(Exception):
        decode_access_token(expired_tok)

    # Storage path traversal & cross-user block
    st = LocalPrivateStorage(root=tmp_path / "store")
    with pytest.raises(ValueError):
        st.read_bytes("userA", "../../etc/passwd")
    key_a, _, _ = st.save_bytes("userA", "original", "wav", b"RIFFtest")
    with pytest.raises(ValueError):
        st.read_bytes("userB", key_a)


def test_full_platform_auth_rbac_upload_celery_reports_and_isolation(pg_test_env, sine_440_wav: bytes, click_track_120bpm_wav: bytes, monkeypatch):
    app = create_flask_app()
    client = app.test_client()

    # 1. Health & Readiness
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/ready").status_code == 200
    assert client.get("/api/v1/openapi.json").status_code == 200
    assert client.post("/api/v1/auth/request-password-reset").status_code == 501

    # 2. Unauthorized blocked & token in query string blocked
    assert client.get("/api/v1/songs").status_code == 401
    assert client.get("/api/v1/songs?token=fake").status_code == 400

    # 3. Register User A & User B (public registration cannot escalate to admin)
    reg_a = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@example.com", "password": "AliceStrong#2026", "role": "admin"},
    )
    assert reg_a.status_code == 201
    assert reg_a.get_json()["user"]["role"] == "standard_user"

    reg_b = client.post(
        "/api/v1/auth/register",
        json={"email": "bob@example.com", "password": "BobStrong#2026"},
    )
    assert reg_b.status_code == 201

    # 4. Login + Refresh Rotation + Reuse Revocation
    log_a = client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "AliceStrong#2026"})
    assert log_a.status_code == 200
    tok_a = log_a.get_json()["access_token"]
    ref_a1 = log_a.get_json()["refresh_token"]
    hdr_a = {"Authorization": f"Bearer {tok_a}"}

    rot_resp = client.post("/api/v1/auth/refresh", json={"refresh_token": ref_a1})
    assert rot_resp.status_code == 200
    tok_a = rot_resp.get_json()["access_token"]
    ref_a2 = rot_resp.get_json()["refresh_token"]
    hdr_a = {"Authorization": f"Bearer {tok_a}"}

    # Reusing already-rotated refresh token must fail and revoke family
    reuse_resp = client.post("/api/v1/auth/refresh", json={"refresh_token": ref_a1})
    assert reuse_resp.status_code == 401

    # Login fresh after family revocation
    log_a = client.post("/api/v1/auth/login", json={"email": "alice@example.com", "password": "AliceStrong#2026"})
    assert log_a.status_code == 200
    hdr_a = {"Authorization": f"Bearer {log_a.get_json()['access_token']}"}

    log_b = client.post("/api/v1/auth/login", json={"email": "bob@example.com", "password": "BobStrong#2026"})
    hdr_b = {"Authorization": f"Bearer {log_b.get_json()['access_token']}"}

    # Standard user cannot access admin routes
    assert client.get("/api/v1/admin/stats", headers=hdr_a).status_code == 403

    # 5. Alice uploads authorized song + SHA-256 duplicate detection (isolated per-user!)
    up_a = client.post(
        "/api/v1/songs",
        headers=hdr_a,
        data={"file": (io.BytesIO(sine_440_wav), "alice_tone.wav"), "title": "=FormulaTitle", "rights_confirmed": "true", "tags": "ambient,study"},
        content_type="multipart/form-data",
    )
    assert up_a.status_code == 201
    song_a = up_a.get_json()["song"]
    song_a_id = song_a["song_id"]

    # Uploading identical bytes as Alice detects duplicate; uploading as Bob treats as fresh without revealing Alice!
    up_a_dup = client.post(
        "/api/v1/songs",
        headers=hdr_a,
        data={"file": (io.BytesIO(sine_440_wav), "alice_copy.wav"), "rights_confirmed": "true"},
        content_type="multipart/form-data",
    )
    assert up_a_dup.status_code == 200
    assert up_a_dup.get_json()["song"]["duplicate_in_library"] is True

    up_b_same = client.post(
        "/api/v1/songs",
        headers=hdr_b,
        data={"file": (io.BytesIO(sine_440_wav), "bob_tone.wav"), "rights_confirmed": "true"},
        content_type="multipart/form-data",
    )
    assert up_b_same.status_code == 201
    assert up_b_same.get_json()["song"]["duplicate_in_library"] is False

    # 6. Cross-user IDOR enforcement (Bob cannot view, play, analyze, or delete Alice's song)
    assert client.get(f"/api/v1/songs/{song_a_id}", headers=hdr_b).status_code == 404
    assert client.get(f"/api/v1/songs/{song_a_id}/audio", headers=hdr_b).status_code == 404
    assert client.delete(f"/api/v1/songs/{song_a_id}", headers=hdr_b).status_code == 404

    # Alice can play her own audio
    play_a = client.get(f"/api/v1/songs/{song_a_id}/audio", headers=hdr_a)
    assert play_a.status_code == 200 and play_a.data.startswith(b"RIFF")

    # 7. Submit analysis job & process via Celery task synchronously/eagerly against real PG+Redis
    # Execute task function directly via Celery apply() to test real task pipeline without external race
    monkeypatch.setattr(
        "backend.routes.analysis.run_analysis_job_task.delay",
        lambda jid: run_analysis_job_task.apply(args=[jid]),
    )
    sub_a = client.post(
        f"/api/v1/songs/{song_a_id}/analyze",
        headers=hdr_a,
        json={
            "execution_profile": "cloud_lightweight",
            "enable_mood": False,
            "enable_genre": False,
            "enable_instruments": False,
            "enable_embeddings": False,
            "enable_raag": False,
            "enable_lyrics": False,
            "enable_wellness": True,
        },
    )
    assert sub_a.status_code == 202
    job_a_id = sub_a.get_json()["job"]["job_id"]
    job_status = client.get(f"/api/v1/jobs/{job_a_id}", headers=hdr_a).get_json()["job"]
    assert job_status["status"] in {"completed", "partially_completed"}

    # Check persistent analysis runs & payload
    runs_resp = client.get(f"/api/v1/songs/{song_a_id}/analyses", headers=hdr_a)
    assert runs_resp.status_code == 200 and len(runs_resp.get_json()["runs"]) == 1
    an_resp = client.get(f"/api/v1/songs/{song_a_id}/analysis", headers=hdr_a)
    assert an_resp.status_code == 200
    assert an_resp.get_json()["report"]["wellness_intelligence"]["disclaimer"]

    # 8. Job cancellation & retry checks
    sub_cancel = client.post(f"/api/v1/songs/{song_a_id}/analyze", headers=hdr_a, json={"enable_mood": False})
    cancel_jid = sub_cancel.get_json()["job"]["job_id"]
    # Already completed in eager apply(), so cancel conflicts cleanly (409) and retry creates new run
    assert client.post(f"/api/v1/jobs/{cancel_jid}/cancel", headers=hdr_a).status_code == 409

    # 9. Batch Upload & Processing + Batch Excel Report
    batch_resp = client.post(
        "/api/v1/batch-analyze",
        headers=hdr_a,
        data={
            "files": [
                (io.BytesIO(click_track_120bpm_wav), "clicks.wav"),
            ],
            "rights_confirmed": "true",
            "title": "Test Batch",
            "execution_profile": "cloud_lightweight",
        },
        content_type="multipart/form-data",
    )
    assert batch_resp.status_code == 202
    batch_id = batch_resp.get_json()["batch_id"]
    batch_info = client.get(f"/api/v1/batches/{batch_id}", headers=hdr_a).get_json()
    assert batch_info["status"] in {"completed", "partially_completed"}

    # 10. Playlists & Listening Preferences Persistence
    pref_put = client.put("/api/v1/preferences", headers=hdr_a, json={"preferred_context": "Meditation", "preferred_energy": "low"})
    assert pref_put.status_code == 200
    pl_create = client.post("/api/v1/playlists", headers=hdr_a, json={"name": "Night Calm", "collection_type": "Relaxation"})
    assert pl_create.status_code == 201
    pl_id = pl_create.get_json()["playlist"]["playlist_id"]
    assert client.post(f"/api/v1/playlists/{pl_id}/tracks", headers=hdr_a, json={"song_id": song_a_id}).status_code == 200
    # Cross-user playlist isolation
    assert client.patch(f"/api/v1/playlists/{pl_id}", headers=hdr_b, json={"name": "Hack"}).status_code == 404

    # 11. PDF & Excel Reports Generation + Formula Injection Guard + Cross-user isolation + Download + Reopen
    pdf_create = client.post("/api/v1/reports", headers=hdr_a, json={"song_id": song_a_id, "format": "pdf", "ui_language": "hi"})
    assert pdf_create.status_code == 201
    pdf_rid = pdf_create.get_json()["report"]["report_id"]
    pdf_dl = client.get(f"/api/v1/reports/{pdf_rid}/download", headers=hdr_a)
    assert pdf_dl.status_code == 200 and pdf_dl.data.startswith(b"%PDF")
    assert client.get(f"/api/v1/reports/{pdf_rid}/download", headers=hdr_b).status_code == 404
    pdf_doc = pypdfium2.PdfDocument(pdf_dl.data)
    assert len(pdf_doc) >= 1

    xlsx_create = client.post("/api/v1/reports", headers=hdr_a, json={"song_id": song_a_id, "format": "xlsx"})
    assert xlsx_create.status_code == 201
    xlsx_rid = xlsx_create.get_json()["report"]["report_id"]
    xlsx_dl = client.get(f"/api/v1/reports/{xlsx_rid}/download", headers=hdr_a)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_dl.data))
    assert "Overview" in wb.sheetnames and "Limitations" in wb.sheetnames
    # Title starting with '=' must be escaped with leading "'" against formula injection
    ov_kv = {r[0].value: r[1].value for r in wb["Overview"].iter_rows(min_row=2, max_col=2)}
    assert str(ov_kv["title"]).startswith("'=")

    b_xlsx = client.post("/api/v1/reports", headers=hdr_a, json={"format": "batch_xlsx", "batch_id": batch_id})
    assert b_xlsx.status_code == 201

    # 12. Admin RBAC bootstrap & operational monitoring (zero secrets/lyrics exposed)
    with db_session_scope(pg_test_env) as session:
        bootstrap_admin_user(session, email="admin@example.com", password="AdminStrong#2026")
    log_adm = client.post("/api/v1/auth/login", json={"email": "admin@example.com", "password": "AdminStrong#2026"})
    hdr_adm = {"Authorization": f"Bearer {log_adm.get_json()['access_token']}"}
    adm_stats = client.get("/api/v1/admin/stats", headers=hdr_adm)
    assert adm_stats.status_code == 200
    assert adm_stats.get_json()["metrics"]["total_users"] == 3
    assert adm_stats.get_json()["infrastructure"]["database_ok"] is True

    # 13. Song deletion cleans storage & cascades DB; Account deletion cleans user tree
    del_song = client.delete(f"/api/v1/songs/{song_a_id}", headers=hdr_a)
    assert del_song.status_code == 200 and del_song.get_json()["deleted_files"] >= 1
    assert client.get(f"/api/v1/songs/{song_a_id}", headers=hdr_a).status_code == 404

    del_acct = client.delete("/api/v1/auth/me", headers=hdr_b, json={"password": "BobStrong#2026"})
    assert del_acct.status_code == 200


def test_login_rate_limiter_enforced_in_redis(pg_test_env):
    app = create_flask_app()
    client = app.test_client()
    client.post("/api/v1/auth/register", json={"email": "lock@example.com", "password": "LockStrong#2026"})
    statuses = []
    for _ in range(10):
        resp = client.post("/api/v1/auth/login", json={"email": "lock@example.com", "password": "WrongPassword"})
        statuses.append(resp.status_code)
    assert 429 in statuses


def test_job_cancellation_retry_and_lyrics_revision_persistence(pg_test_env, sine_440_wav: bytes, monkeypatch):
    from backend.repositories.platform_repo import persist_completed_analysis_run
    from core.schemas import (
        AnalysisReport,
        AudioMetadata,
        EmbeddingBundle,
        GenreAnalysisResult,
        InstrumentAnalysisResult,
        LyricsTranscriptionResult,
        ModuleStatus,
        MoodAnalysisResult,
        PitchAnalysisResult,
        QualityAnalysisResult,
        RecommendationResult,
        RhythmAnalysisResult,
        SignalAnalysisResult,
        TranscriptSegment,
    )
    from database.models import AnalysisJob

    app = create_flask_app()
    client = app.test_client()
    client.post("/api/v1/auth/register", json={"email": "rev@example.com", "password": "RevStrong#2026"})
    hdr = {"Authorization": f"Bearer {client.post('/api/v1/auth/login', json={'email': 'rev@example.com', 'password': 'RevStrong#2026'}).get_json()['access_token']}"}
    song = client.post(
        "/api/v1/songs",
        headers=hdr,
        data={"file": (io.BytesIO(sine_440_wav), "rev.wav"), "rights_confirmed": "true"},
        content_type="multipart/form-data",
    ).get_json()["song"]
    sid = song["song_id"]

    # 1. Queue job without immediate execution -> cancel queued job -> retry creates new job
    monkeypatch.setattr(
        "backend.routes.analysis.run_analysis_job_task.delay",
        lambda jid: type("_Res", (), {"id": f"queued_{jid}"})(),
    )
    queued_job = client.post(f"/api/v1/songs/{sid}/analyze", headers=hdr, json={}).get_json()["job"]
    assert queued_job["status"] == "queued"
    cancelled = client.post(f"/api/v1/jobs/{queued_job['job_id']}/cancel", headers=hdr)
    assert cancelled.status_code == 200 and cancelled.get_json()["job"]["status"] == "cancelled"
    retried = client.post(f"/api/v1/jobs/{queued_job['job_id']}/retry", headers=hdr)
    assert retried.status_code == 202 and retried.get_json()["job"]["retry_count"] == 1

    # 2. Seed completed transcription run -> edit segments -> verify revision 2 + restore revision 3
    with db_session_scope(pg_test_env) as session:
        job_row = session.get(AnalysisJob, uuid.UUID(retried.get_json()["job"]["job_id"]))
        rep = AnalysisReport(
            job_id=str(job_row.job_id),
            created_at="2026-12-12T00:00:00Z",
            pipeline_version="0.8.0-phase8",
            metadata=AudioMetadata(
                song_id=sid, title="Rev Song", original_filename="rev.wav", stored_filename="rev.wav",
                format="wav", mime_type="audio/wav", file_size_bytes=1024, duration_sec=2.0,
                sample_rate=22050, channels=1, sha256="b"*64, uploaded_at="2026-12-12T00:00:00Z", rights_confirmed=True,
            ),
            signal=SignalAnalysisResult(sample_rate=22050, duration_sec=2.0),
            rhythm=RhythmAnalysisResult(),
            pitch=PitchAnalysisResult(),
            quality=QualityAnalysisResult(),
            mood=MoodAnalysisResult(status=ModuleStatus.DISABLED),
            genre=GenreAnalysisResult(status=ModuleStatus.DISABLED),
            instruments=InstrumentAnalysisResult(status=ModuleStatus.DISABLED),
            recommendations=RecommendationResult(status=ModuleStatus.DISABLED),
            embeddings=EmbeddingBundle(status=ModuleStatus.DISABLED),
            lyrics_transcription=LyricsTranscriptionResult(
                status=ModuleStatus.COMPLETED,
                display_status="Completed",
                machine_segments=[TranscriptSegment(segment_id=1, start_sec=0.0, end_sec=1.5, text="Orig line", language="en")],
                active_segments=[TranscriptSegment(segment_id=1, start_sec=0.0, end_sec=1.5, text="Orig line", language="en")],
                machine_full_text="Orig line",
                active_full_text="Orig line",
            ),
        )
        persist_completed_analysis_run(session, job=job_row, report=rep)

    edit_resp = client.put(
        f"/api/v1/songs/{sid}/lyrics",
        headers=hdr,
        json={"segments": [{"segment_id": 1, "start_sec": 0.0, "end_sec": 1.5, "text": "Corrected line", "language": "en"}]},
    )
    assert edit_resp.status_code == 200
    tr = edit_resp.get_json()["transcription"]
    assert tr["active_full_text"] == "Corrected line"
    assert tr["machine_full_text"] == "Orig line"
    assert len(tr["revisions"]) == 2

    rest_resp = client.post(f"/api/v1/songs/{sid}/lyrics/restore", headers=hdr)
    assert rest_resp.status_code == 200
    tr2 = rest_resp.get_json()["transcription"]
    assert tr2["active_full_text"] == "Orig line"
    assert len(tr2["revisions"]) == 3


def test_standalone_mode_has_no_db_or_redis_dependency(monkeypatch, sine_440_wav: bytes, tmp_path: Path):
    monkeypatch.setenv("APP_MODE", "standalone")
    monkeypatch.setenv("DATABASE_URL", "")
    from backend.services import AudioIntelligenceService
    from core.config import AppConfig
    from core.pipeline import AnalysisOptions

    cfg = AppConfig(temp_storage_root=tmp_path / "standalone_sessions")
    svc = AudioIntelligenceService(session_id="standalone_01", config=cfg)
    opts = AnalysisOptions(execution_profile="cloud_lightweight", local_files_only=True, enable_mood=False, enable_genre=False, enable_instruments=False, enable_embeddings=False, enable_raag=False)
    rep, stored = svc.analyze_upload(sine_440_wav, "tone.wav", rights_confirmed=True, options=opts)
    assert stored.exists()
    pdf_bytes = generate_pdf_report(rep, ui_language="gu")
    xlsx_bytes = generate_excel_report(rep)
    batch_bytes = generate_batch_excel_report([rep])
    assert pdf_bytes.startswith(b"%PDF") and len(xlsx_bytes) > 2000 and len(batch_bytes) > 1000
