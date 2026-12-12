"""Phase 6 automated tests: Faster-Whisper EN/HI/GU ASR, hallucination gates, LID,
manual editing, 6-direction CT2 NLLB-200 translation, XLM-R sentiment, themes,
UTF-8 subtitle exports, formula-injection escaping, failure fallbacks, and isolation.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from backend.services import AudioIntelligenceService
from core.config import AppConfig
from core.pipeline import AnalysisOptions
from core.schemas import LyricsTranscriptionResult, ModuleStatus, TranscriptSegment
from engines.language_detection import analyze_languages
from engines.lyrical_sentiment import analyze_lyrical_sentiment
from engines.lyrical_themes import analyze_lyrical_themes
from engines.lyrics_extraction import (
    _has_degenerate_internal_loop,
    apply_user_transcript_edits,
    compute_wer_cer,
    create_manual_transcript,
    extract_lyrics,
    normalize_text_for_scoring,
    restore_machine_transcript,
)
from engines.translation import translate_lyrics
from reports.exporters import _sanitize_csv_cell
from tests.conftest import make_wav_bytes

EVAL_DIR = Path(__file__).resolve().parent.parent / "tmp" / "eval_samples"


def test_silence_instrumental_and_hallucination_rejection(silence_wav: bytes, sine_440_wav: bytes):
    # 1. Silence rejected cleanly
    y_sil, sr_sil = sf.read(io.BytesIO(silence_wav), dtype="float32")
    res_sil = extract_lyrics(y_sil, sr_sil, model_choice="base", local_files_only=True)
    assert res_sil.status == ModuleStatus.UNABLE_TO_DETERMINE

    # 2. Pure 440 Hz static tone rejected cleanly
    y_sin, sr_sin = sf.read(io.BytesIO(sine_440_wav), dtype="float32")
    res_sin = extract_lyrics(y_sin, sr_sin, model_choice="base", local_files_only=True)
    assert res_sin.status == ModuleStatus.UNABLE_TO_DETERMINE

    # 3. Low vocal activity ratio gate rejects instrumental track
    noise_vocal_gate = (0.05 * np.random.default_rng(11).standard_normal(22050 * 3)).astype(np.float32)
    res_inst = extract_lyrics(
        noise_vocal_gate,
        22050,
        model_choice="base",
        vocal_activity_ratio=0.01,
        local_files_only=True,
    )
    assert res_inst.status == ModuleStatus.UNABLE_TO_DETERMINE

    # 4. Intra-segment degenerate loop detector distinguishes hallucination from real chorus
    assert _has_degenerate_internal_loop("la la la la la la la la la la") is True
    assert _has_degenerate_internal_loop("we rise again with hope in our hearts") is False


def test_real_english_hindi_gujarati_whisper_inference_and_metrics():
    en_path = EVAL_DIR / "en_sam.wav"
    hi_path = EVAL_DIR / "hi_lekha.wav"
    gu_path = EVAL_DIR / "gu_0.wav"
    if not (en_path.exists() and hi_path.exists() and gu_path.exists()):
        pytest.skip("Local spoken eval WAV fixtures not present in tmp/eval_samples")

    # English inference (small) + WER/CER
    y_en, sr_en = sf.read(str(en_path), dtype="float32")
    res_en = extract_lyrics(y_en, sr_en, model_choice="small", language_hint="auto", local_files_only=True)
    assert res_en.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}
    assert res_en.detected_language == "en"
    assert len(res_en.active_segments) >= 1
    assert all(0.0 <= s.start_sec <= s.end_sec for s in res_en.active_segments)
    en_scores = compute_wer_cer(
        "The morning sun rises quietly over the calm river while music plays softly.",
        res_en.active_full_text,
    )
    assert en_scores["wer"] is not None and en_scores["wer"] <= 0.10

    # Hindi Devanagari inference (small) + normalization
    y_hi, sr_hi = sf.read(str(hi_path), dtype="float32")
    res_hi = extract_lyrics(y_hi, sr_hi, model_choice="small", language_hint="hi", local_files_only=True)
    assert res_hi.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}
    assert any("\u0900" <= ch <= "\u097f" for ch in res_hi.active_full_text)
    hi_scores = compute_wer_cer("यह सुबह का संगीत हमारे मन को शांति और खुशी देता है।", res_hi.active_full_text)
    assert hi_scores["cer"] is not None and hi_scores["cer"] <= 0.30

    # Gujarati script inference (gujarati-ct2)
    y_gu, sr_gu = sf.read(str(gu_path), dtype="float32")
    res_gu = extract_lyrics(y_gu, sr_gu, model_choice="gujarati-ct2", language_hint="gu", local_files_only=True)
    assert res_gu.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}
    assert any("\u0a80" <= ch <= "\u0aff" for ch in res_gu.active_full_text)

    # Real mixed EN + HI audio end-to-end transcription & language timeline
    y_mix = np.concatenate([y_en, np.zeros(16000, dtype=np.float32), y_hi])
    res_mix = extract_lyrics(y_mix, 16000, model_choice="small", language_hint="auto", local_files_only=True)
    lid_mix = analyze_languages(res_mix)
    assert lid_mix.mixed_language_detected is True
    assert "en" in lid_mix.language_distribution_pct and "hi" in lid_mix.language_distribution_pct


def test_language_detection_mixed_non_target_preservation_and_editing():
    # Mixed Hindi + English + French segment (preserves French rather than forcing EN/HI/GU)
    segs = [
        TranscriptSegment(segment_id=1, start_sec=0.0, end_sec=3.0, text="यह सुबह का संगीत बहुत सुंदर है।", language="hi"),
        TranscriptSegment(segment_id=2, start_sec=3.0, end_sec=6.0, text="Let the morning music bring peace to your heart.", language="en"),
        TranscriptSegment(segment_id=3, start_sec=6.0, end_sec=9.0, text="La musique du matin apporte la paix intérieure.", language="fr"),
    ]
    lyr = LyricsTranscriptionResult(
        status=ModuleStatus.COMPLETED,
        display_status="3 segments",
        detected_language="hi",
        machine_segments=[s.model_copy(deep=True) for s in segs],
        active_segments=segs,
        machine_full_text="\n".join(s.text for s in segs),
        active_full_text="\n".join(s.text for s in segs),
    )
    lid = analyze_languages(lyr)
    assert lid.status == ModuleStatus.COMPLETED
    assert lid.mixed_language_detected is True
    assert "fr" in lid.language_distribution_pct
    assert len(lid.code_switching_candidates) >= 1

    # User manual edit keeps original machine transcript intact & marks downstream stale
    edited = apply_user_transcript_edits(
        lyr,
        [
            TranscriptSegment(segment_id=1, start_sec=0.0, end_sec=3.0, text="आशा और शांति का नया सवेरा है।", language="hi"),
            segs[1],
        ],
    )
    assert edited.has_user_edits is True
    assert edited.stale_downstream is True
    assert edited.last_edited_at is not None
    assert "बहुत सुंदर" in edited.machine_full_text
    assert "नया सवेरा" in edited.active_full_text

    restored = restore_machine_transcript(edited)
    assert restored.has_user_edits is False
    assert "बहुत सुंदर" in restored.active_full_text


def test_translation_all_six_directions_and_model_fallback():
    test_cases = [
        ("en", "hi", "The morning light brings joy.", "\u0900", "\u097f"),
        ("en", "gu", "The morning light brings joy.", "\u0a80", "\u0aff"),
        ("hi", "en", "यह सुबह का संगीत मन को शांति देता है।", "a", "z"),
        ("hi", "gu", "यह सुबह का संगीत मन को शांति देता है।", "\u0a80", "\u0aff"),
        ("gu", "en", "આ સુંદર સવાર મનને શાંતિ અને આનંદ આપે છે.", "a", "z"),
        ("gu", "hi", "આ સુંદર સવાર મનને શાંતિ અને આનંદ આપે છે.", "\u0900", "\u097f"),
    ]
    for src, tgt, text, lo_cp, hi_cp in test_cases:
        lyr = create_manual_transcript(text, duration_sec=6.0, language=src)
        trn = translate_lyrics(lyr, target_language=tgt, local_files_only=True)
        assert trn.status == ModuleStatus.COMPLETED, f"Failed {src}->{tgt}: {trn.unable_to_determine_reason}"
        assert trn.used_pivot is False
        assert len(trn.segments) == 1
        assert trn.segments[0].start_sec == 0.0
        assert any(lo_cp <= ch.lower() <= hi_cp for ch in trn.translated_full_text), f"Unexpected script for {src}->{tgt}: {trn.translated_full_text}"

    # Failure fallback when model missing offline
    lyr_en = create_manual_transcript("Peaceful morning light.", duration_sec=4.0, language="en")
    bad_trn = translate_lyrics(lyr_en, target_language="hi", model_id="nonexistent/missing-ct2-model", local_files_only=True)
    assert bad_trn.status == ModuleStatus.FAILED


def test_lyrical_sentiment_themes_exports_and_pipeline_isolation(tmp_path: Path):
    # Test Mixed sentiment & heuristic theme matching with segment evidence
    mixed_segs = [
        TranscriptSegment(segment_id=1, start_sec=0.0, end_sec=4.0, text="Joyful morning sunshine brings peace and happiness to my heart.", language="en"),
        TranscriptSegment(segment_id=2, start_sec=4.0, end_sec=8.0, text="Broken promises and bitter tears leave only sorrow and pain.", language="en"),
    ]
    lyr_mix = LyricsTranscriptionResult(
        status=ModuleStatus.COMPLETED,
        display_status="2 segments",
        detected_language="en",
        machine_segments=[s.model_copy(deep=True) for s in mixed_segs],
        active_segments=mixed_segs,
        machine_full_text="\n".join(s.text for s in mixed_segs),
        active_full_text="\n".join(s.text for s in mixed_segs),
    )
    sent_res = analyze_lyrical_sentiment(lyr_mix, local_files_only=True)
    assert sent_res.status == ModuleStatus.COMPLETED
    assert sent_res.overall_label == "Mixed"
    assert len(sent_res.segments) == 2

    thm_res = analyze_lyrical_themes(lyr_mix)
    assert thm_res.status == ModuleStatus.COMPLETED
    assert thm_res.score_type == "uncalibrated_heuristic_keyword_match_score"
    themes_found = {t.theme for t in thm_res.themes}
    assert "Sadness" in themes_found and ("Celebration" in themes_found or "Nature" in themes_found)

    # Formula injection guard
    assert _sanitize_csv_cell("=CMD('calc')") == "'=CMD('calc')"
    assert _sanitize_csv_cell("+1+1") == "'+1+1"

    # End-to-end service report, subtitle formats (UTF-8), pipeline fault isolation & session deletion
    cfg = AppConfig(temp_storage_root=tmp_path / "sessions")
    svc = AudioIntelligenceService("phase6_sess_a", config=cfg)
    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    wav_b = make_wav_bytes((0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), sr=sr)
    rep, p_audio = svc.analyze_upload(
        wav_b,
        "tone_phase6.wav",
        rights_confirmed=True,
        options=AnalysisOptions(
            execution_profile="cloud_lightweight",
            enable_mood=False,
            enable_genre=False,
            enable_instruments=False,
            enable_embeddings=False,
            enable_source_separation=False,
            enable_vocal_analysis=False,
            enable_raag=False,
            enable_lyrics=True,
            whisper_model="nonexistent/broken-whisper-repo",
            local_files_only=True,
        ),
    )
    # Failed ASR does not break Phases 1-2 or pipeline
    assert rep.quality.technical_quality_index > 0
    assert rep.lyrics_transcription.status == ModuleStatus.UNABLE_TO_DETERMINE  # static sine rejected cleanly before model load

    # Attach Devanagari & Gujarati lyrics report to verify UTF-8 SRT/VTT/LRC/JSON/CSV
    multi_lyr = create_manual_transcript("यह सुबह का गीत है\nઆ સુંદર સવાર છે", duration_sec=6.0, language="hi")
    rep_u = rep.model_copy(update={"lyrics_transcription": multi_lyr})
    srt = svc.export_lyrics_srt(rep_u)
    vtt = svc.export_lyrics_vtt(rep_u)
    lrc = svc.export_lyrics_lrc(rep_u)
    assert "00:00:00,000 -->" in srt and "यह सुबह का गीत है" in srt
    assert vtt.startswith("WEBVTT") and "આ સુંદર સવાર છે" in vtt
    assert "[00:00.00]" in lrc
    csv_out = svc.export_csv(rep_u)
    assert "यह सुबह का गीत है" in csv_out
    parsed_json = json.loads(svc.export_json(rep_u))
    assert parsed_json["lyrics_transcription"]["active_full_text"] == multi_lyr.active_full_text

    # Deletion cleans artifact cleanly and sessions remain isolated
    svc_b = AudioIntelligenceService("phase6_sess_b", config=cfg)
    assert svc_b.storage.get_file_path(rep.metadata.stored_filename) is None
    assert svc.delete_song_artifacts(rep.metadata.stored_filename, song_id=rep.metadata.song_id) is True
    assert not p_audio.exists()
