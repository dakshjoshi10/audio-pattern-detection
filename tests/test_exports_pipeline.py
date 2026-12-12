"""Tests for end-to-end pipeline, JSON/CSV export consistency, session isolation, and deletion."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from backend.services import AudioIntelligenceService
from core.config import AppConfig
from core.pipeline import AnalysisOptions


def test_pipeline_export_consistency_and_deletion(temp_storage, sine_440_wav: bytes):
    service = AudioIntelligenceService(session_id=temp_storage.session_id, config=temp_storage.config)
    opts = AnalysisOptions(execution_profile="cloud_lightweight", local_files_only=True)
    report, stored_path = service.analyze_upload(
        file_bytes=sine_440_wav,
        filename="pipeline_tone.wav",
        title="Pipeline 440Hz Tone",
        rights_confirmed=True,
        options=opts,
    )
    assert stored_path.exists()
    assert report.metadata.title == "Pipeline 440Hz Tone"

    # JSON export consistency
    json_str = service.export_json(report, include_arrays=False)
    parsed = json.loads(json_str)
    assert parsed["metadata"]["song_id"] == report.metadata.song_id
    assert parsed["metadata"]["sample_rate"] == report.metadata.sample_rate
    assert parsed["quality"]["technical_quality_index"] == report.quality.technical_quality_index
    assert parsed["mood"]["display_status"] == report.mood.display_status
    assert parsed["genre"]["display_status"] == report.genre.display_status
    assert parsed["instruments"]["display_status"] == report.instruments.display_status
    assert parsed["raag_intelligence"]["display_status"] == report.raag_intelligence.display_status
    assert parsed["lyrics_transcription"]["display_status"] == report.lyrics_transcription.display_status
    assert parsed["language_detection"]["display_status"] == report.language_detection.display_status
    assert parsed["wellness_intelligence"]["display_status"] == report.wellness_intelligence.display_status
    assert "does not provide medical diagnosis" in parsed["wellness_intelligence"]["disclaimer"]
    assert parsed["future_modules"]["raag_supervised_ml"]["display_status"] == "Model not configured"

    # CSV export consistency
    csv_str = service.export_csv(report)
    df = pd.read_csv(io.StringIO(csv_str))
    kv = dict(zip(df["metric"], df["value"]))
    assert kv["song_id"] == report.metadata.song_id
    assert float(kv["technical_quality_index"]) == report.quality.technical_quality_index
    assert str(kv["mood_status"]) == report.mood.display_status
    assert str(kv["raag_status"]) == report.raag_intelligence.display_status

    # Deletion removes physical temp file
    deleted = service.delete_song_artifacts(report.metadata.stored_filename)
    assert deleted is True
    assert not stored_path.exists()


def test_session_storage_isolation(tmp_path: Path, sine_440_wav: bytes):
    cfg = AppConfig(temp_storage_root=tmp_path / "sessions")
    svc_a = AudioIntelligenceService(session_id="user_session_a", config=cfg)
    svc_b = AudioIntelligenceService(session_id="user_session_b", config=cfg)

    opts = AnalysisOptions(
        enable_mood=False,
        enable_genre=False,
        enable_instruments=False,
        enable_embeddings=False,
    )
    rep_a, path_a = svc_a.analyze_upload(sine_440_wav, "a.wav", options=opts)
    assert path_a.exists()
    # Session B cannot access or delete Session A's file
    assert svc_b.storage.get_file_path(rep_a.metadata.stored_filename) is None
    assert svc_b.delete_song_artifacts(rep_a.metadata.stored_filename) is False
    assert path_a.exists()
