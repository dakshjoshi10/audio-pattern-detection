"""Framework-agnostic audio analysis pipeline shared by Streamlit and future Flask services."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from core.audio_loader import validate_and_load_audio
from core.config import EXECUTION_PROFILES, AppConfig, get_config
from core.preprocessing import prepare_analysis_mono, to_mono
from core.schemas import (
    AnalysisReport,
    AutoTuneEvidenceResult,
    FutureModuleResult,
    GenreAnalysisResult,
    InstrumentAnalysisResult,
    LanguageDetectionResult,
    LyricalSentimentResult,
    LyricalThemeResult,
    LyricsTranscriptionResult,
    LyricsTranslationResult,
    ModuleStatus,
    MoodAnalysisResult,
    RaagIntelligenceResult,
    SourceSeparationResult,
    UserListeningPreferences,
    VocalIntelligenceResult,
    WellnessIntelligenceResult,
)
from core.storage import SessionStorageManager
from engines.autotune_analysis import analyze_pitch_correction_evidence
from engines.genre_detection import analyze_genre
from engines.instrument_detection import analyze_instruments
from engines.language_detection import analyze_languages
from engines.lyrical_sentiment import analyze_lyrical_sentiment
from engines.lyrical_themes import analyze_lyrical_themes
from engines.lyrics_extraction import extract_lyrics
from engines.model_manager import (
    ASTInferenceBundle,
    CLAPInferenceBundle,
    ModelUnavailableError,
    run_ast_inference,
    run_clap_inference,
)
from engines.mood_detection import ALL_TARGET_MOODS, CLAP_MOOD_PROMPTS, _CLAP_REJECT_PROMPT, analyze_mood
from engines.pitch_analysis import analyze_pitch
from engines.quality_analysis import analyze_quality
from engines.raag_detection import analyze_raag
from engines.recommendation_engine import generate_recommendations
from engines.rhythm_analysis import analyze_rhythm
from engines.signal_analysis import analyze_signal
from engines.similarity_engine import build_embedding_bundle
from engines.source_separation import run_source_separation
from engines.translation import translate_lyrics
from engines.vocal_analysis import analyze_vocals
from engines.wellness_engine import analyze_wellness


@dataclass(frozen=True)
class AnalysisOptions:
    """Per-job Phase 3, Phase 4, Phase 5 & Phase 6 AI execution options."""

    execution_profile: Optional[str] = None
    enable_mood: Optional[bool] = None
    enable_genre: Optional[bool] = None
    enable_instruments: Optional[bool] = None
    enable_embeddings: Optional[bool] = None
    enable_recommendations: Optional[bool] = None
    enable_source_separation: Optional[bool] = None
    enable_vocal_analysis: Optional[bool] = None
    enable_autotune_evidence: Optional[bool] = None
    separation_device: Optional[str] = None
    unload_separation_after: Optional[bool] = None
    enable_raag: Optional[bool] = None
    raag_tradition_filter: str = "auto"
    raag_melody_source: str = "auto"
    manual_tonic_hz: Optional[float] = None
    manual_tonic_note: Optional[str] = None
    raag_window_sec: Optional[float] = None
    raag_hop_sec: Optional[float] = None
    enable_lyrics: Optional[bool] = None
    whisper_model: Optional[str] = None
    lyrics_source_mode: str = "auto"
    lyrics_language: str = "auto"
    enable_translation: Optional[bool] = None
    translation_target_language: str = "en"
    enable_lyrical_sentiment: Optional[bool] = None
    enable_lyrical_themes: Optional[bool] = None
    auto_separate_if_missing: bool = False
    unload_nlp_after: Optional[bool] = None
    enable_wellness: Optional[bool] = None
    listening_preferences: Optional[UserListeningPreferences] = None
    local_files_only: Optional[bool] = None


def _current_rss_mb() -> Optional[float]:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    except Exception:
        return None


def _run_phase4_block(
    raw_samples: np.ndarray,
    orig_sr: int,
    y_mono_22k: np.ndarray,
    sr_22k: int,
    song_id: str,
    storage: SessionStorageManager,
    cfg: AppConfig,
    use_sep: bool,
    use_vocal: bool,
    use_autotune: bool,
    sep_device: str,
    local_only: bool,
    unload_after: bool,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[SourceSeparationResult, VocalIntelligenceResult, AutoTuneEvidenceResult]:
    """Execute Phase 4 source separation -> vocal intelligence -> pitch-correction evidence."""
    sep_arrays = run_source_separation(
        samples=raw_samples,
        orig_sr=orig_sr,
        song_id=song_id,
        storage=storage,
        enabled=use_sep,
        max_duration_sec=cfg.max_separation_duration_sec,
        chunk_sec=cfg.separation_chunk_sec,
        overlap_sec=cfg.separation_overlap_sec,
        device=sep_device,
        local_files_only=local_only,
        unload_after=unload_after,
        progress_cb=progress_cb,
    )

    sep_res = sep_arrays.result
    if sep_res.status == ModuleStatus.COMPLETED and sep_arrays.vocals_mono.size > 0:
        v_input = sep_arrays.vocals_mono
        v_sr = sep_arrays.sample_rate
        v_accomp = sep_arrays.instrumental_mono
        input_source = "isolated_vocal_stem"
    else:
        v_input = y_mono_22k
        v_sr = sr_22k
        v_accomp = None
        input_source = "full_mix_fallback"

    try:
        vocal_res, raw_vocal_arrays = analyze_vocals(
            y_vocal=v_input,
            sr=v_sr,
            y_accompaniment=v_accomp,
            input_source=input_source,
            segment_sec=cfg.vocal_segment_sec,
            enabled=use_vocal,
        )
    except Exception as exc:
        vocal_res = VocalIntelligenceResult(
            status=ModuleStatus.FAILED,
            display_status="Failed",
            input_source=input_source,
            limitations=[f"Vocal intelligence failed: {exc}"],
            unable_to_determine_reason=str(exc),
        )
        raw_vocal_arrays = {}

    try:
        autotune_res = analyze_pitch_correction_evidence(
            raw_vocal_arrays=raw_vocal_arrays,
            input_source=vocal_res.input_source,
            vocal_to_accompaniment_db=vocal_res.vocal_to_accompaniment_db,
            segment_sec=cfg.vocal_segment_sec,
            enabled=use_autotune and use_vocal,
        )
    except Exception as exc:
        autotune_res = AutoTuneEvidenceResult(
            status=ModuleStatus.FAILED,
            display_status="Failed",
            evidence_category="Unable to determine",
            limitations=[f"Pitch-correction estimator failed: {exc}"],
            unable_to_determine_reason=str(exc),
        )

    return sep_res, vocal_res, autotune_res, (sep_arrays.vocals_mono, sep_arrays.sample_rate) if sep_res.status == ModuleStatus.COMPLETED else (None, None)


def run_raag_pipeline_on_existing_report(
    report: AnalysisReport,
    audio_path: Path,
    storage: SessionStorageManager,
    config: Optional[AppConfig] = None,
    options: Optional[AnalysisOptions] = None,
) -> AnalysisReport:
    """Run or rerun Phase 5 Raag Intelligence on an existing track without rerunning Phase 1–4."""
    import soundfile as sf

    cfg = config or get_config()
    opts = options or AnalysisOptions()

    file_bytes = audio_path.read_bytes()
    loaded = validate_and_load_audio(
        file_bytes=file_bytes,
        original_filename=report.metadata.original_filename,
        stored_path=audio_path,
        song_id=report.metadata.song_id,
        title=report.metadata.title,
        rights_confirmed=report.metadata.rights_confirmed,
        config=cfg,
    )
    y_mono, sr_analysis = prepare_analysis_mono(
        loaded.samples, orig_sr=loaded.sample_rate, target_sr=cfg.analysis_sample_rate
    )

    # Reuse existing separated vocal stem on disk if available
    y_iso_vox = None
    vox_sr = None
    if report.source_separation.status == ModuleStatus.COMPLETED and "vocals" in report.source_separation.stems:
        stem_path = storage.get_stem_path(report.source_separation.stems["vocals"].stored_filename)
        if stem_path and stem_path.exists():
            v_data, v_s_sr = sf.read(str(stem_path), dtype="float32", always_2d=False)
            y_iso_vox = to_mono(v_data)
            vox_sr = int(v_s_sr)

    try:
        raag_res = analyze_raag(
            y_mono=y_mono,
            sr=sr_analysis,
            y_isolated_vocal=y_iso_vox,
            vocal_sr=vox_sr,
            manual_tonic_hz=opts.manual_tonic_hz,
            manual_tonic_note=opts.manual_tonic_note,
            tradition_filter=opts.raag_tradition_filter,
            melody_source=opts.raag_melody_source,
            window_sec=opts.raag_window_sec or cfg.raag_segment_sec,
            hop_sec=opts.raag_hop_sec or cfg.raag_hop_sec,
            min_segment_sec=cfg.raag_min_segment_sec,
            enabled=True if opts.enable_raag is None else opts.enable_raag,
        )
    except Exception as exc:
        raag_res = RaagIntelligenceResult(
            status=ModuleStatus.FAILED,
            display_status="Failed",
            limitations=[f"Raag intelligence error: {exc}"],
            unable_to_determine_reason=str(exc),
        )

    telemetry = dict(report.model_telemetry)
    telemetry["raag_inference_time_sec"] = raag_res.inference_time_sec
    return report.model_copy(update={"raag_intelligence": raag_res, "model_telemetry": telemetry})


def _run_phase6_block(
    y_mono: np.ndarray,
    sr_analysis: int,
    y_iso_vox: Optional[np.ndarray],
    vox_sr: Optional[int],
    vocal_activity_ratio: Optional[float],
    cfg: AppConfig,
    opts: AnalysisOptions,
    profile: dict,
    local_only: bool,
    unload_nlp: bool,
) -> tuple[
    LyricsTranscriptionResult,
    LanguageDetectionResult,
    LyricsTranslationResult,
    LyricalSentimentResult,
    LyricalThemeResult,
]:
    """Execute sequential, fault-isolated Phase 6 transcription -> LID -> themes -> translation -> sentiment."""
    use_lyrics = (
        bool(profile.get("use_lyrics_transcription", False))
        if opts.enable_lyrics is None
        else opts.enable_lyrics
    )
    whisper_choice = opts.whisper_model or str(profile.get("whisper_model", cfg.whisper_model_id))
    if opts.lyrics_language == "gu" and opts.whisper_model is None and cfg.execution_profile == "local_advanced":
        whisper_choice = "gujarati-ct2"

    try:
        lyrics_res = extract_lyrics(
            y_mono=y_mono,
            sr=sr_analysis,
            y_isolated_vocal=y_iso_vox,
            vocal_sr=vox_sr,
            source_mode=opts.lyrics_source_mode,
            language_hint=opts.lyrics_language,
            model_choice=whisper_choice,
            compute_type=cfg.whisper_compute_type,
            vocal_activity_ratio=vocal_activity_ratio if opts.lyrics_source_mode != "original_mix" and y_iso_vox is not None else None,
            local_files_only=local_only,
            unload_after=unload_nlp,
            enabled=use_lyrics,
        )
    except Exception as exc:
        lyrics_res = LyricsTranscriptionResult(
            status=ModuleStatus.FAILED,
            display_status="Transcription failed",
            unable_to_determine_reason=str(exc),
        )

    return _run_phase6_text_downstream(
        lyrics_res=lyrics_res,
        cfg=cfg,
        opts=opts,
        profile=profile,
        local_only=local_only,
        unload_nlp=unload_nlp,
    )


def _run_phase6_text_downstream(
    lyrics_res: LyricsTranscriptionResult,
    cfg: AppConfig,
    opts: AnalysisOptions,
    profile: dict,
    local_only: bool,
    unload_nlp: bool,
) -> tuple[
    LyricsTranscriptionResult,
    LanguageDetectionResult,
    LyricsTranslationResult,
    LyricalSentimentResult,
    LyricalThemeResult,
]:
    """Run LID, Themes, optional Translation, and optional Lyrical Sentiment over active transcript segments."""
    try:
        lang_res = analyze_languages(lyrics_res=lyrics_res, enabled=True if lyrics_res.active_segments or lyrics_res.detected_language else (lyrics_res.status != ModuleStatus.DISABLED))
    except Exception as exc:
        lang_res = LanguageDetectionResult(
            status=ModuleStatus.FAILED,
            display_status="Language detection failed",
            unable_to_determine_reason=str(exc),
        )

    use_themes = cfg.enable_lyrical_themes if opts.enable_lyrical_themes is None else opts.enable_lyrical_themes
    try:
        theme_res = analyze_lyrical_themes(lyrics_res=lyrics_res, enabled=use_themes and bool(lyrics_res.active_segments))
    except Exception as exc:
        theme_res = LyricalThemeResult(
            status=ModuleStatus.FAILED,
            display_status="Theme analysis failed",
            unable_to_determine_reason=str(exc),
        )

    use_trans = bool(profile.get("use_translation", False)) if opts.enable_translation is None else opts.enable_translation
    try:
        trans_res = translate_lyrics(
            lyrics_res=lyrics_res,
            target_language=opts.translation_target_language,
            model_id=cfg.translation_model_id,
            local_files_only=local_only,
            unload_after=unload_nlp,
            allow_noncommercial=cfg.allow_noncommercial_models,
            enabled=use_trans,
        )
    except Exception as exc:
        trans_res = LyricsTranslationResult(
            status=ModuleStatus.FAILED,
            display_status="Translation failed",
            model_name=cfg.translation_model_id,
            unable_to_determine_reason=str(exc),
        )

    use_sent = (
        bool(profile.get("use_sentiment", False))
        if opts.enable_lyrical_sentiment is None
        else opts.enable_lyrical_sentiment
    )
    try:
        sent_res = analyze_lyrical_sentiment(
            lyrics_res=lyrics_res,
            translation_res=trans_res if trans_res.status == ModuleStatus.COMPLETED else None,
            model_id=cfg.sentiment_model_id,
            local_files_only=local_only,
            unload_after=unload_nlp,
            enabled=use_sent and bool(lyrics_res.active_segments),
        )
    except Exception as exc:
        sent_res = LyricalSentimentResult(
            status=ModuleStatus.FAILED,
            display_status="Sentiment failed",
            model_name=cfg.sentiment_model_id,
            unable_to_determine_reason=str(exc),
        )

    if lyrics_res.stale_downstream and (trans_res.status == ModuleStatus.COMPLETED or sent_res.status == ModuleStatus.COMPLETED):
        lyrics_res = lyrics_res.model_copy(update={"stale_downstream": False})

    return lyrics_res, lang_res, trans_res, sent_res, theme_res


def run_lyrics_pipeline_on_existing_report(
    report: AnalysisReport,
    audio_path: Path,
    storage: SessionStorageManager,
    config: Optional[AppConfig] = None,
    options: Optional[AnalysisOptions] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> AnalysisReport:
    """Run Phase 6 transcription & downstream NLP on an existing track without rerunning Phases 1–5.

    Optionally triggers Phase 4 vocal separation first ONLY if `auto_separate_if_missing=True` and
    no vocal stem exists on disk yet (never repeating already-completed separation).
    """
    import soundfile as sf

    cfg = config or get_config()
    opts = options or AnalysisOptions(enable_lyrics=True)
    profile_name = opts.execution_profile or report.execution_profile
    profile = EXECUTION_PROFILES.get(profile_name, EXECUTION_PROFILES["cloud_lightweight"])
    local_only = cfg.ai_local_files_only if opts.local_files_only is None else opts.local_files_only
    unload_nlp = (profile_name == "cloud_lightweight") if opts.unload_nlp_after is None else opts.unload_nlp_after

    file_bytes = audio_path.read_bytes()
    loaded = validate_and_load_audio(
        file_bytes=file_bytes,
        original_filename=report.metadata.original_filename,
        stored_path=audio_path,
        song_id=report.metadata.song_id,
        title=report.metadata.title,
        rights_confirmed=report.metadata.rights_confirmed,
        config=cfg,
    )
    y_mono, sr_analysis = prepare_analysis_mono(
        loaded.samples, orig_sr=loaded.sample_rate, target_sr=cfg.analysis_sample_rate
    )

    sep_res = report.source_separation
    vocal_res = report.vocal_intelligence
    auto_res = report.autotune

    y_iso_vox = None
    vox_sr = None
    if sep_res.status == ModuleStatus.COMPLETED and "vocals" in sep_res.stems:
        stem_path = storage.get_stem_path(sep_res.stems["vocals"].stored_filename)
        if stem_path and stem_path.exists():
            v_data, v_s_sr = sf.read(str(stem_path), dtype="float32", always_2d=False)
            y_iso_vox = to_mono(v_data)
            vox_sr = int(v_s_sr)

    if y_iso_vox is None and opts.auto_separate_if_missing:
        sep_dev = opts.separation_device or cfg.separation_device
        sep_res, vocal_res, auto_res, (y_iso_vox, vox_sr) = _run_phase4_block(
            raw_samples=loaded.samples,
            orig_sr=loaded.sample_rate,
            y_mono_22k=y_mono,
            sr_22k=sr_analysis,
            song_id=report.metadata.song_id,
            storage=storage,
            cfg=cfg,
            use_sep=True,
            use_vocal=True,
            use_autotune=cfg.enable_autotune_evidence,
            sep_device=sep_dev,
            local_only=local_only,
            unload_after=True,
            progress_cb=progress_cb,
        )

    vox_act = vocal_res.vocal_activity_ratio if (y_iso_vox is not None and vocal_res.status == ModuleStatus.COMPLETED) else None

    eff_opts = AnalysisOptions(
        execution_profile=profile_name,
        enable_lyrics=True if opts.enable_lyrics is None else opts.enable_lyrics,
        whisper_model=opts.whisper_model,
        lyrics_source_mode=opts.lyrics_source_mode,
        lyrics_language=opts.lyrics_language,
        enable_translation=False if opts.enable_translation is None else opts.enable_translation,
        translation_target_language=opts.translation_target_language,
        enable_lyrical_sentiment=True if opts.enable_lyrical_sentiment is None else opts.enable_lyrical_sentiment,
        enable_lyrical_themes=True if opts.enable_lyrical_themes is None else opts.enable_lyrical_themes,
        local_files_only=local_only,
        unload_nlp_after=unload_nlp,
    )

    lyr_res, lang_res, trn_res, sent_res, thm_res = _run_phase6_block(
        y_mono=y_mono,
        sr_analysis=sr_analysis,
        y_iso_vox=y_iso_vox,
        vox_sr=vox_sr,
        vocal_activity_ratio=vox_act,
        cfg=cfg,
        opts=eff_opts,
        profile=profile,
        local_only=local_only,
        unload_nlp=unload_nlp,
    )

    telemetry = dict(report.model_telemetry)
    telemetry["lyrics_inference_time_sec"] = lyr_res.inference_time_sec
    telemetry["translation_inference_time_sec"] = trn_res.inference_time_sec
    telemetry["lyrical_sentiment_inference_time_sec"] = sent_res.inference_time_sec

    return report.model_copy(
        update={
            "source_separation": sep_res,
            "vocal_intelligence": vocal_res,
            "autotune": auto_res,
            "lyrics_transcription": lyr_res,
            "language_detection": lang_res,
            "lyrics_translation": trn_res,
            "lyrical_sentiment": sent_res,
            "lyrical_themes": thm_res,
            "model_telemetry": telemetry,
        }
    )


def run_translation_on_existing_report(
    report: AnalysisReport,
    target_language: str = "en",
    source_language_override: str = "auto",
    config: Optional[AppConfig] = None,
    local_files_only: Optional[bool] = None,
    unload_after: bool = False,
) -> AnalysisReport:
    """Translate active (or user-corrected) lyrics without re-running ASR or DSP."""
    cfg = config or get_config()
    l_only = cfg.ai_local_files_only if local_files_only is None else local_files_only
    trn_res = translate_lyrics(
        lyrics_res=report.lyrics_transcription,
        target_language=target_language,
        source_language_override=source_language_override,
        model_id=cfg.translation_model_id,
        local_files_only=l_only,
        unload_after=unload_after,
        allow_noncommercial=cfg.allow_noncommercial_models,
        enabled=True,
    )
    telemetry = dict(report.model_telemetry)
    telemetry["translation_inference_time_sec"] = trn_res.inference_time_sec
    lyr = report.lyrics_transcription.model_copy(update={"stale_downstream": False}) if trn_res.status == ModuleStatus.COMPLETED else report.lyrics_transcription
    return report.model_copy(
        update={
            "lyrics_transcription": lyr,
            "lyrics_translation": trn_res,
            "model_telemetry": telemetry,
        }
    )


def run_lyrical_nlp_on_existing_report(
    report: AnalysisReport,
    config: Optional[AppConfig] = None,
    run_sentiment: bool = True,
    run_themes: bool = True,
    local_files_only: Optional[bool] = None,
    unload_after: bool = False,
) -> AnalysisReport:
    """Re-run Language ID, Lyrical Sentiment, and Lyrical Themes over current active lyrics."""
    cfg = config or get_config()
    l_only = cfg.ai_local_files_only if local_files_only is None else local_files_only

    lang_res = analyze_languages(lyrics_res=report.lyrics_transcription, enabled=True)
    thm_res = analyze_lyrical_themes(lyrics_res=report.lyrics_transcription, enabled=run_themes)
    trn_if_fresh = report.lyrics_translation if (report.lyrics_translation.status == ModuleStatus.COMPLETED and not report.lyrics_translation.is_stale) else None
    sent_res = analyze_lyrical_sentiment(
        lyrics_res=report.lyrics_transcription,
        translation_res=trn_if_fresh,
        model_id=cfg.sentiment_model_id,
        local_files_only=l_only,
        unload_after=unload_after,
        enabled=run_sentiment,
    )
    lyr = report.lyrics_transcription.model_copy(update={"stale_downstream": False})
    telemetry = dict(report.model_telemetry)
    telemetry["lyrical_sentiment_inference_time_sec"] = sent_res.inference_time_sec
    return report.model_copy(
        update={
            "lyrics_transcription": lyr,
            "language_detection": lang_res,
            "lyrical_themes": thm_res,
            "lyrical_sentiment": sent_res,
            "model_telemetry": telemetry,
        }
    )


def run_wellness_pipeline_on_existing_report(
    report: AnalysisReport,
    preferences: Optional[UserListeningPreferences] = None,
    config: Optional[AppConfig] = None,
    enabled: bool = True,
) -> AnalysisReport:
    """Run or refresh Phase 7 wellness research intelligence cleanly without re-running Phases 1–6."""
    cfg = config or get_config()
    eff_enabled = enabled and cfg.enable_wellness_intelligence
    try:
        well_res = analyze_wellness(report, preferences=preferences, enabled=eff_enabled)
    except Exception as exc:
        well_res = WellnessIntelligenceResult(
            status=ModuleStatus.FAILED,
            display_status="Wellness engine failed",
            limitations=[f"Wellness analysis error: {exc}"],
            unable_to_determine_reason=str(exc),
        )
    telemetry = dict(report.model_telemetry)
    telemetry["wellness_inference_time_sec"] = well_res.inference_time_sec
    return report.model_copy(update={"wellness_intelligence": well_res, "model_telemetry": telemetry})


def run_vocal_pipeline_on_existing_report(
    report: AnalysisReport,
    audio_path: Path,
    storage: SessionStorageManager,
    config: Optional[AppConfig] = None,
    options: Optional[AnalysisOptions] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> AnalysisReport:
    """Run Phase 4 source separation & vocal analysis on an existing uploaded track without rerunning Phase 1–3."""
    cfg = config or get_config()
    opts = options or AnalysisOptions()
    profile_name = opts.execution_profile or report.execution_profile
    profile = EXECUTION_PROFILES.get(profile_name, EXECUTION_PROFILES["cloud_lightweight"])

    use_sep = bool(profile.get("use_source_separation", False)) if opts.enable_source_separation is None else opts.enable_source_separation
    use_vocal = cfg.enable_vocal_analysis if opts.enable_vocal_analysis is None else opts.enable_vocal_analysis
    use_auto = cfg.enable_autotune_evidence if opts.enable_autotune_evidence is None else opts.enable_autotune_evidence
    local_only = cfg.ai_local_files_only if opts.local_files_only is None else opts.local_files_only
    sep_dev = opts.separation_device or cfg.separation_device
    unload_after = (profile_name == "cloud_lightweight") if opts.unload_separation_after is None else opts.unload_separation_after

    file_bytes = audio_path.read_bytes()
    loaded = validate_and_load_audio(
        file_bytes=file_bytes,
        original_filename=report.metadata.original_filename,
        stored_path=audio_path,
        song_id=report.metadata.song_id,
        title=report.metadata.title,
        rights_confirmed=report.metadata.rights_confirmed,
        config=cfg,
    )
    y_mono, sr_analysis = prepare_analysis_mono(
        loaded.samples, orig_sr=loaded.sample_rate, target_sr=cfg.analysis_sample_rate
    )

    sep_res, vocal_res, auto_res, _ = _run_phase4_block(
        raw_samples=loaded.samples,
        orig_sr=loaded.sample_rate,
        y_mono_22k=y_mono,
        sr_22k=sr_analysis,
        song_id=report.metadata.song_id,
        storage=storage,
        cfg=cfg,
        use_sep=use_sep,
        use_vocal=use_vocal,
        use_autotune=use_auto,
        sep_device=sep_dev,
        local_only=local_only,
        unload_after=unload_after,
        progress_cb=progress_cb,
    )

    telemetry = dict(report.model_telemetry)
    telemetry["separation_loaded"] = sep_res.status == ModuleStatus.COMPLETED
    telemetry["separation_inference_time_sec"] = sep_res.inference_time_sec
    telemetry["separation_peak_rss_mb"] = sep_res.peak_rss_mb

    return report.model_copy(
        update={
            "source_separation": sep_res,
            "vocal_intelligence": vocal_res,
            "autotune": auto_res,
            "model_telemetry": telemetry,
        }
    )


def run_full_analysis_pipeline(
    file_bytes: bytes,
    original_filename: str,
    storage: SessionStorageManager,
    title: Optional[str] = None,
    rights_confirmed: bool = False,
    config: Optional[AppConfig] = None,
    options: Optional[AnalysisOptions] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[AnalysisReport, Path]:
    """Validate, store, decode, and execute Phase 1-4 engines with fault isolation."""
    cfg = config or get_config()
    opts = options or AnalysisOptions()

    profile_name = opts.execution_profile or cfg.execution_profile
    if profile_name not in EXECUTION_PROFILES:
        profile_name = "cloud_lightweight"
    profile = EXECUTION_PROFILES[profile_name]

    use_mood = cfg.enable_mood if opts.enable_mood is None else opts.enable_mood
    use_genre = cfg.enable_genre if opts.enable_genre is None else opts.enable_genre
    use_inst = cfg.enable_instruments if opts.enable_instruments is None else opts.enable_instruments
    use_emb = cfg.enable_embeddings if opts.enable_embeddings is None else opts.enable_embeddings
    use_rec = cfg.enable_recommendations if opts.enable_recommendations is None else opts.enable_recommendations
    use_sep = bool(profile.get("use_source_separation", False)) if opts.enable_source_separation is None else opts.enable_source_separation
    use_vocal = cfg.enable_vocal_analysis if opts.enable_vocal_analysis is None else opts.enable_vocal_analysis
    use_auto = cfg.enable_autotune_evidence if opts.enable_autotune_evidence is None else opts.enable_autotune_evidence
    sep_dev = opts.separation_device or cfg.separation_device
    unload_sep = (profile_name == "cloud_lightweight") if opts.unload_separation_after is None else opts.unload_separation_after
    local_only = cfg.ai_local_files_only if opts.local_files_only is None else opts.local_files_only

    song_id = f"song_{uuid.uuid4().hex[:12]}"
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    ext = Path(original_filename).suffix.lower().lstrip(".") or "bin"

    stored_filename, stored_path = storage.save_uploaded_bytes(file_bytes, ext)
    try:
        loaded = validate_and_load_audio(
            file_bytes=file_bytes,
            original_filename=original_filename,
            stored_path=stored_path,
            song_id=song_id,
            title=title,
            rights_confirmed=rights_confirmed,
            config=cfg,
        )
    except Exception:
        storage.delete_file(stored_filename)
        raise

    y_mono, sr_analysis = prepare_analysis_mono(
        loaded.samples,
        orig_sr=loaded.sample_rate,
        target_sr=cfg.analysis_sample_rate,
    )

    # Phase 1 & 2 deterministic DSP engines
    signal_res = analyze_signal(y_mono, sr_analysis)
    rhythm_res = analyze_rhythm(y_mono, sr_analysis)
    pitch_res = analyze_pitch(
        y_mono,
        sr_analysis,
        max_pyin_duration_sec=cfg.pyin_max_duration_sec,
    )
    quality_res = analyze_quality(loaded.samples, loaded.sample_rate)

    warnings = list(signal_res.warnings)

    # Phase 3 shared neural model inference (fault-isolated)
    ast_bundle: Optional[ASTInferenceBundle] = None
    clap_bundle: Optional[CLAPInferenceBundle] = None
    ast_error: Optional[str] = None
    clap_error: Optional[str] = None

    need_ast = any([use_genre, use_inst, (use_mood and not profile["use_clap"]), (use_emb and not profile["use_clap"])])
    need_clap = bool(profile["use_clap"] and (use_mood or use_emb))

    rss_before = _current_rss_mb()

    if need_ast and signal_res.rms_peak >= 1e-5:
        try:
            ast_bundle = run_ast_inference(
                y_mono=y_mono,
                sr=sr_analysis,
                model_id=cfg.ast_model_id,
                chunk_sec=float(profile["chunk_sec"]),
                max_chunks=int(profile["max_chunks"]),
                local_files_only=local_only,
                device=str(profile["device"]),
                extract_embedding=use_emb,
            )
        except ModelUnavailableError as exc:
            ast_error = str(exc)
            warnings.append(f"AST model unavailable: {ast_error}")
        except Exception as exc:
            ast_error = f"Unexpected AST inference error: {exc}"
            warnings.append(ast_error)

    if need_clap and signal_res.rms_peak >= 1e-5:
        try:
            prompts = [CLAP_MOOD_PROMPTS[m] for m in ALL_TARGET_MOODS] + [_CLAP_REJECT_PROMPT]
            clap_bundle = run_clap_inference(
                y_mono=y_mono,
                sr=sr_analysis,
                text_prompts=prompts,
                model_id=cfg.clap_model_id,
                chunk_sec=min(float(profile["chunk_sec"]), 6.0),
                max_chunks=int(profile["max_chunks"]),
                local_files_only=local_only,
                device=str(profile["device"]),
            )
        except ModelUnavailableError as exc:
            clap_error = str(exc)
            warnings.append(f"CLAP model unavailable: {clap_error}")
        except Exception as exc:
            clap_error = f"Unexpected CLAP inference error: {exc}"
            warnings.append(clap_error)

    if profile["use_clap"] and clap_error and use_mood:
        mood_res = MoodAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Model unavailable",
            model_name=cfg.clap_model_id,
            supported_labels=list(ALL_TARGET_MOODS),
            limitations=[clap_error],
            unable_to_determine_reason=clap_error,
        )
    elif (not profile["use_clap"]) and ast_error and use_mood:
        mood_res = MoodAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Model unavailable",
            model_name=cfg.ast_model_id,
            limitations=[ast_error],
            unable_to_determine_reason=ast_error,
        )
    else:
        try:
            mood_res = analyze_mood(
                y_mono=y_mono,
                sr=sr_analysis,
                signal=signal_res,
                rhythm=rhythm_res,
                pitch=pitch_res,
                ast_bundle=ast_bundle,
                clap_bundle=clap_bundle,
                use_clap=bool(profile["use_clap"]),
                ast_model_id=cfg.ast_model_id,
                clap_model_id=cfg.clap_model_id,
                chunk_sec=float(profile["chunk_sec"]),
                max_chunks=int(profile["max_chunks"]),
                local_files_only=local_only,
                device=str(profile["device"]),
                enabled=use_mood,
            )
        except Exception as exc:
            mood_res = MoodAnalysisResult(
                status=ModuleStatus.FAILED,
                display_status="Failed",
                model_name=cfg.clap_model_id if profile["use_clap"] else cfg.ast_model_id,
                limitations=[str(exc)],
                unable_to_determine_reason=f"Mood engine failed: {exc}",
            )

    if ast_error and use_genre:
        genre_res = GenreAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Model unavailable",
            model_name=cfg.ast_model_id,
            limitations=[ast_error],
            unable_to_determine_reason=ast_error,
        )
    else:
        try:
            genre_res = analyze_genre(
                y_mono=y_mono,
                sr=sr_analysis,
                ast_bundle=ast_bundle,
                ast_model_id=cfg.ast_model_id,
                chunk_sec=float(profile["chunk_sec"]),
                max_chunks=int(profile["max_chunks"]),
                local_files_only=local_only,
                device=str(profile["device"]),
                enabled=use_genre,
            )
        except Exception as exc:
            genre_res = GenreAnalysisResult(
                status=ModuleStatus.FAILED,
                display_status="Failed",
                model_name=cfg.ast_model_id,
                limitations=[str(exc)],
                unable_to_determine_reason=f"Genre engine failed: {exc}",
            )

    if ast_error and use_inst:
        inst_res = InstrumentAnalysisResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Model unavailable",
            model_name=cfg.ast_model_id,
            limitations=[ast_error],
            unable_to_determine_reason=ast_error,
        )
    else:
        try:
            inst_res = analyze_instruments(
                y_mono=y_mono,
                sr=sr_analysis,
                ast_bundle=ast_bundle,
                ast_model_id=cfg.ast_model_id,
                chunk_sec=float(profile["chunk_sec"]),
                max_chunks=int(profile["max_chunks"]),
                local_files_only=local_only,
                device=str(profile["device"]),
                enabled=use_inst,
            )
        except Exception as exc:
            inst_res = InstrumentAnalysisResult(
                status=ModuleStatus.FAILED,
                display_status="Failed",
                model_name=cfg.ast_model_id,
                limitations=[str(exc)],
                unable_to_determine_reason=f"Instrument engine failed: {exc}",
            )

    rec_res = generate_recommendations(
        signal=signal_res,
        rhythm=rhythm_res,
        quality=quality_res,
        mood=mood_res,
        genre=genre_res,
        instruments=inst_res,
        enabled=use_rec,
    )

    emb_bundle = build_embedding_bundle(
        signal=signal_res,
        rhythm=rhythm_res,
        quality=quality_res,
        ast_bundle=ast_bundle,
        clap_bundle=clap_bundle,
        enabled=use_emb,
    )

    # Phase 4 sequential execution (HDemucs clears AST/CLAP cache first if loaded)
    sep_res, vocal_res, auto_res, (iso_vox_mono, iso_vox_sr) = _run_phase4_block(
        raw_samples=loaded.samples,
        orig_sr=loaded.sample_rate,
        y_mono_22k=y_mono,
        sr_22k=sr_analysis,
        song_id=song_id,
        storage=storage,
        cfg=cfg,
        use_sep=use_sep,
        use_vocal=use_vocal,
        use_autotune=use_auto,
        sep_device=sep_dev,
        local_only=local_only,
        unload_after=unload_sep,
        progress_cb=progress_cb,
    )

    # Phase 5 Raag Intelligence (fault-isolated, reuses isolated vocal stem if separated)
    use_raag = cfg.enable_raag_analysis if opts.enable_raag is None else opts.enable_raag
    try:
        raag_res = analyze_raag(
            y_mono=y_mono,
            sr=sr_analysis,
            y_isolated_vocal=iso_vox_mono,
            vocal_sr=iso_vox_sr,
            manual_tonic_hz=opts.manual_tonic_hz,
            manual_tonic_note=opts.manual_tonic_note,
            tradition_filter=opts.raag_tradition_filter,
            melody_source=opts.raag_melody_source,
            window_sec=opts.raag_window_sec or cfg.raag_segment_sec,
            hop_sec=opts.raag_hop_sec or cfg.raag_hop_sec,
            min_segment_sec=cfg.raag_min_segment_sec,
            enabled=use_raag,
        )
    except Exception as exc:
        raag_res = RaagIntelligenceResult(
            status=ModuleStatus.FAILED,
            display_status="Failed",
            limitations=[f"Raag intelligence error: {exc}"],
            unable_to_determine_reason=str(exc),
        )

    # Phase 6 Multilingual Lyrics, Language Detection, Translation, Sentiment & Themes (fault-isolated)
    vox_act_ratio = vocal_res.vocal_activity_ratio if (iso_vox_mono is not None and vocal_res.status == ModuleStatus.COMPLETED) else None
    unload_nlp = (profile_name == "cloud_lightweight") if opts.unload_nlp_after is None else opts.unload_nlp_after
    lyrics_res, lang_res, trans_res, lyr_sent_res, lyr_theme_res = _run_phase6_block(
        y_mono=y_mono,
        sr_analysis=sr_analysis,
        y_iso_vox=iso_vox_mono,
        vox_sr=iso_vox_sr,
        vocal_activity_ratio=vox_act_ratio,
        cfg=cfg,
        opts=opts,
        profile=profile,
        local_only=local_only,
        unload_nlp=unload_nlp,
    )

    rss_after = _current_rss_mb()
    use_wellness = cfg.enable_wellness_intelligence if opts.enable_wellness is None else opts.enable_wellness

    # Future supervised ML module (Phase 9 CompMusic Zenodo 7278505 training) remains not configured
    future_modules = {
        "raag_supervised_ml": FutureModuleResult(
            module_name="raag_classifier_supervised",
            status=ModuleStatus.NOT_CONFIGURED,
            display_status="Model not configured",
            model_name="Not trained (Phase 9 planned)",
            limitations=["Supervised Raag ML training on CompMusic Zenodo 7278505 (3.36 GiB) is planned for Phase 9."],
            unable_to_determine_reason="0 trained supervised Raag classes; experimental DTW/Swara reference matching runs instead.",
        ),
    }

    report = AnalysisReport(
        job_id=job_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        pipeline_version=cfg.app_version,
        execution_profile=profile_name,
        config_snapshot={
            "max_upload_size_mb": cfg.max_upload_size_mb,
            "max_audio_duration_sec": cfg.max_audio_duration_sec,
            "analysis_sample_rate": cfg.analysis_sample_rate,
            "allow_external_apis": cfg.allow_external_apis,
            "execution_profile": profile_name,
            "ai_toggles": {
                "mood": use_mood,
                "genre": use_genre,
                "instruments": use_inst,
                "embeddings": use_emb,
                "recommendations": use_rec,
                "source_separation": use_sep,
                "vocal_analysis": use_vocal,
                "autotune_evidence": use_auto,
                "raag_intelligence": use_raag,
                "lyrics_transcription": lyrics_res.status != ModuleStatus.DISABLED,
                "translation": trans_res.status != ModuleStatus.DISABLED,
                "lyrical_sentiment": lyr_sent_res.status != ModuleStatus.DISABLED,
                "wellness_intelligence": use_wellness,
            },
        },
        model_telemetry={
            "ast_loaded": ast_bundle is not None,
            "ast_load_time_sec": ast_bundle.load_time_sec if ast_bundle else None,
            "ast_inference_time_sec": ast_bundle.inference_time_sec if ast_bundle else None,
            "clap_loaded": clap_bundle is not None,
            "clap_load_time_sec": clap_bundle.load_time_sec if clap_bundle else None,
            "clap_inference_time_sec": clap_bundle.inference_time_sec if clap_bundle else None,
            "separation_loaded": sep_res.status == ModuleStatus.COMPLETED,
            "separation_inference_time_sec": sep_res.inference_time_sec,
            "separation_peak_rss_mb": sep_res.peak_rss_mb,
            "raag_inference_time_sec": raag_res.inference_time_sec,
            "lyrics_inference_time_sec": lyrics_res.inference_time_sec,
            "translation_inference_time_sec": trans_res.inference_time_sec,
            "lyrical_sentiment_inference_time_sec": lyr_sent_res.inference_time_sec,
            "rss_before_ai_mb": rss_before,
            "rss_after_all_mb": rss_after,
        },
        metadata=loaded.metadata,
        signal=signal_res,
        rhythm=rhythm_res,
        pitch=pitch_res,
        quality=quality_res,
        mood=mood_res,
        genre=genre_res,
        instruments=inst_res,
        recommendations=rec_res,
        embeddings=emb_bundle,
        source_separation=sep_res,
        vocal_intelligence=vocal_res,
        autotune=auto_res,
        raag_intelligence=raag_res,
        lyrics_transcription=lyrics_res,
        language_detection=lang_res,
        lyrics_translation=trans_res,
        lyrical_sentiment=lyr_sent_res,
        lyrical_themes=lyr_theme_res,
        future_modules=future_modules,
        warnings=warnings,
    )

    # Phase 7 lightweight Wellness Research Intelligence (reuses all computed Phases 1–6 outputs)
    try:
        well_res = analyze_wellness(report, preferences=opts.listening_preferences, enabled=use_wellness)
    except Exception as exc:
        well_res = WellnessIntelligenceResult(
            status=ModuleStatus.FAILED,
            display_status="Wellness engine failed",
            limitations=[f"Wellness analysis error: {exc}"],
            unable_to_determine_reason=str(exc),
        )
    telemetry = dict(report.model_telemetry)
    telemetry["wellness_inference_time_sec"] = well_res.inference_time_sec
    report = report.model_copy(update={"wellness_intelligence": well_res, "model_telemetry": telemetry})
    return report, stored_path
