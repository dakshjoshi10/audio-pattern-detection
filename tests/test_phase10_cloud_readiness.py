"""Phase 10 tests: Cloud lightweight readiness, graceful missing-neural-pkg fallback, exports, and privacy guards."""

from __future__ import annotations

import builtins
import importlib
import json
from pathlib import Path

from backend.services import AudioIntelligenceService
from core.config import AppConfig
from core.pipeline import AnalysisOptions
from core.schemas import AnalysisReport, ModuleStatus
from engines.model_manager import ModelUnavailableError, get_ast_model, get_clap_model
from engines.source_separation import run_source_separation
from reports.excel_exporter import generate_batch_excel_report, generate_excel_report


def test_default_cloud_standalone_config(monkeypatch):
    monkeypatch.delenv("APP_MODE", raising=False)
    monkeypatch.delenv("EXECUTION_PROFILE", raising=False)
    cfg = AppConfig()
    assert cfg.app_mode == "standalone"
    assert cfg.is_full_platform is False
    assert cfg.execution_profile == "cloud_lightweight"
    assert cfg.enable_source_separation is False
    assert cfg.enable_lyrics_transcription is False


def test_all_13_standalone_pages_importable():
    page_modules = [
        "pages.dashboard",
        "pages.upload_music",
        "pages.music_library",
        "pages.audio_analysis",
        "pages.mood_genre",
        "pages.instrument_intelligence",
        "pages.vocal_intelligence",
        "pages.raag_intelligence",
        "pages.lyrics_language",
        "pages.wellness_research",
        "pages.song_comparison",
        "pages.reports",
        "pages.settings",
    ]
    for mod_name in page_modules:
        mod = importlib.import_module(mod_name)
        assert callable(getattr(mod, "render", None)), f"{mod_name} missing callable render()"


def test_graceful_fallback_when_neural_packages_missing(monkeypatch, temp_storage, sine_440_wav: bytes):
    real_import = builtins.__import__
    blocked = {"torch", "torchaudio", "transformers", "faster_whisper", "ctranslate2"}

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in blocked:
            raise ImportError(f"Simulated lightweight cloud absence of '{top}'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)

    # Clear cached AST/CLAP handles if already populated
    import engines.model_manager as mm
    monkeypatch.setattr(mm, "_LOADED_MODELS", {})

    try:
        get_ast_model(local_files_only=True)
        assert False, "Expected ModelUnavailableError when transformers/torch absent"
    except ModelUnavailableError as exc:
        assert "transformers" in str(exc) or "torch" in str(exc)

    try:
        get_clap_model(local_files_only=True)
        assert False, "Expected ModelUnavailableError when transformers/torch absent"
    except ModelUnavailableError as exc:
        assert "transformers" in str(exc) or "torch" in str(exc)

    service = AudioIntelligenceService(session_id=temp_storage.session_id, config=temp_storage.config)
    opts = AnalysisOptions(execution_profile="cloud_lightweight", local_files_only=True)
    report, stored_path = service.analyze_upload(
        file_bytes=sine_440_wav,
        filename="cloud_fallback.wav",
        title="Cloud Fallback Sine",
        rights_confirmed=True,
        options=opts,
    )
    assert stored_path.exists()
    assert report.signal.status == ModuleStatus.COMPLETED
    assert report.rhythm.status in {ModuleStatus.COMPLETED, ModuleStatus.UNABLE_TO_DETERMINE}
    assert report.pitch.status == ModuleStatus.COMPLETED
    assert report.quality.status == ModuleStatus.COMPLETED
    assert report.wellness_intelligence.status in {
        ModuleStatus.COMPLETED,
        ModuleStatus.PARTIAL,
        ModuleStatus.UNABLE_TO_DETERMINE,
    }
    # Mood/Genre/Instruments should fail gracefully without crashing the pipeline
    assert report.mood.status in {ModuleStatus.FAILED, ModuleStatus.UNABLE_TO_DETERMINE}
    assert report.genre.status in {ModuleStatus.FAILED, ModuleStatus.UNABLE_TO_DETERMINE}
    assert report.instruments.status in {ModuleStatus.FAILED, ModuleStatus.UNABLE_TO_DETERMINE}

    # Source separation handles missing torch gracefully
    import numpy as np
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(22050) / 22050)).astype(np.float32)
    sep_out = run_source_separation(
        samples=tone,
        orig_sr=22050,
        song_id=report.metadata.song_id,
        storage=temp_storage,
        enabled=True,
        local_files_only=True,
    )
    assert sep_out.result.status in {ModuleStatus.FAILED, ModuleStatus.UNABLE_TO_DETERMINE}
    assert sep_out.vocals_mono.size == 0


def test_standalone_excel_batch_and_archive_roundtrip(temp_storage, sine_440_wav: bytes):
    service = AudioIntelligenceService(session_id=temp_storage.session_id, config=temp_storage.config)
    opts = AnalysisOptions(
        execution_profile="cloud_lightweight",
        enable_mood=False,
        enable_genre=False,
        enable_instruments=False,
        enable_embeddings=False,
    )
    report, _ = service.analyze_upload(
        file_bytes=sine_440_wav,
        filename="cloud_export.wav",
        title="Cloud Export Test",
        rights_confirmed=True,
        options=opts,
    )
    xlsx_bytes = generate_excel_report(report)
    assert xlsx_bytes[:2] == b"PK" and len(xlsx_bytes) > 1000

    batch_bytes = generate_batch_excel_report([report])
    assert batch_bytes[:2] == b"PK" and len(batch_bytes) > 1000

    json_str = service.export_json(report, include_arrays=False)
    restored = AnalysisReport.model_validate(json.loads(json_str))
    assert restored.metadata.song_id == report.metadata.song_id
    assert restored.metadata.title == "Cloud Export Test"


def test_raag_pdf_and_excel_exporters_handle_populated_raag(temp_storage):
    import io
    import numpy as np
    import soundfile as sf
    from reports.pdf_exporter import generate_pdf_report

    sr = 22050
    t = np.linspace(0, 4.0, int(4.0 * sr), endpoint=False)
    freqs = [261.63, 293.66, 329.63, 369.99, 392.00, 440.00, 493.88, 523.25]
    sig = np.zeros_like(t)
    seg = len(t) // len(freqs)
    for i, f in enumerate(freqs):
        s = i * seg
        e = (i + 1) * seg if i < len(freqs) - 1 else len(t)
        sig[s:e] = 0.28 * np.sin(2 * np.pi * f * t[s:e]) + 0.08 * np.sin(2 * np.pi * 130.81 * t[s:e])
    buf = io.BytesIO()
    sf.write(buf, sig.astype(np.float32), sr, format="WAV")

    service = AudioIntelligenceService(session_id=temp_storage.session_id, config=temp_storage.config)
    opts = AnalysisOptions(
        execution_profile="cloud_lightweight",
        enable_mood=False,
        enable_genre=False,
        enable_instruments=False,
        enable_embeddings=False,
    )
    report, _ = service.analyze_upload(
        file_bytes=buf.getvalue(),
        filename="yaman_export.wav",
        title="Yaman Export Check",
        rights_confirmed=True,
        options=opts,
    )
    assert report.raag_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}
    xlsx_bytes = generate_excel_report(report)
    assert xlsx_bytes[:2] == b"PK" and len(xlsx_bytes) > 1000
    pdf_bytes = generate_pdf_report(report, ui_language="en")
    assert pdf_bytes[:4] == b"%PDF" and len(pdf_bytes) > 5000


def test_gitignore_contains_mandatory_privacy_exclusions():
    gitignore_path = Path(__file__).resolve().parent.parent / ".gitignore"
    text = gitignore_path.read_text(encoding="utf-8")
    for pattern in [
        ".venv/",
        ".env",
        "Audio_Pattern_Detection_Simple_Design.docx",
        "data/private_storage/",
        "data/datasets/",
        "tmp/",
        "*.wav",
        "*.safetensors",
    ]:
        assert pattern in text, f"Missing mandatory .gitignore pattern: {pattern}"
