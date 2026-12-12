"""Comprehensive Phase 3 tests: AST/CLAP inference, label mapping, failure isolation, recommendations, similarity."""

from __future__ import annotations

import numpy as np
import pytest

from backend.services import AudioIntelligenceService
from core.config import AppConfig
from core.pipeline import AnalysisOptions
from core.schemas import (
    ModuleStatus,
    QualityAnalysisResult,
    RhythmAnalysisResult,
    SignalAnalysisResult,
)
from engines.genre_detection import AST_GENRE_MAP, analyze_genre
from engines.instrument_detection import AST_INSTRUMENT_MAP, analyze_instruments
from engines.model_manager import (
    ASTInferenceBundle,
    ModelUnavailableError,
    get_ast_model,
    get_clap_model,
)
from engines.mood_detection import AST_MOOD_MAP, analyze_mood
from engines.recommendation_engine import generate_recommendations
from engines.similarity_engine import compute_similarity_matrix, cosine_similarity
from tests.conftest import make_wav_bytes


def _synthetic_groove_wav(duration_sec: float = 4.0, sr: int = 22050) -> bytes:
    """Create a multi-harmonic percussive + chordal synthetic WAV for technical E2E model execution."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    # Chord progression + kick pulse every 0.5s (120 BPM)
    chord = (
        0.22 * np.sin(2 * np.pi * 261.63 * t)
        + 0.18 * np.sin(2 * np.pi * 329.63 * t)
        + 0.18 * np.sin(2 * np.pi * 392.00 * t)
        + 0.10 * np.sin(2 * np.pi * 523.25 * t)
    )
    kick = np.zeros_like(t)
    for beat_t in np.arange(0.0, duration_sec - 0.1, 0.5):
        idx = int(beat_t * sr)
        n_k = min(int(0.08 * sr), len(t) - idx)
        tk = np.linspace(0, 0.08, n_k, endpoint=False)
        kick[idx : idx + n_k] += 0.5 * np.sin(2 * np.pi * (120.0 * np.exp(-tk * 22.0)) * tk) * np.exp(-tk * 25.0)
    mix = np.clip(chord + kick, -0.95, 0.95).astype(np.float32)
    return make_wav_bytes(mix, sr=sr)


def test_supported_label_maps_exist_in_ast_config():
    _, model, _, _ = get_ast_model(local_files_only=True)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    valid_labels = set(id2label.values())

    for mood, raw_names in AST_MOOD_MAP.items():
        for raw in raw_names:
            assert raw in valid_labels, f"Missing AST mood label {raw} for {mood}"

    for genre, raw_names in AST_GENRE_MAP.items():
        for raw in raw_names:
            assert raw in valid_labels, f"Missing AST genre label {raw} for {genre}"

    for inst, spec in AST_INSTRUMENT_MAP.items():
        for raw in spec["audioset"]:
            assert raw in valid_labels, f"Missing AST instrument label {raw} for {inst}"


def test_real_end_to_end_ast_and_clap_inference(temp_storage):
    wav_bytes = _synthetic_groove_wav(duration_sec=4.0)
    svc = AudioIntelligenceService(session_id=temp_storage.session_id, config=temp_storage.config)

    # 1. Cloud Lightweight Profile (AST only)
    rep_cloud, _ = svc.analyze_upload(
        wav_bytes,
        "groove_cloud.wav",
        title="Groove Cloud",
        rights_confirmed=True,
        options=AnalysisOptions(execution_profile="cloud_lightweight", local_files_only=True),
    )
    assert rep_cloud.execution_profile == "cloud_lightweight"
    assert rep_cloud.model_telemetry["ast_loaded"] is True
    assert rep_cloud.model_telemetry["clap_loaded"] is False
    assert rep_cloud.embeddings.method == "ast_hidden_embedding_768"
    assert rep_cloud.embeddings.neural_embedding_dim == 768
    assert len(rep_cloud.mood.segments) >= 1
    assert rep_cloud.mood.segments[0].start_sec == 0.0
    assert abs(rep_cloud.mood.segments[0].end_sec - 4.0) <= 0.1
    assert "Hindustani" in rep_cloud.genre.unsupported_labels
    assert "Harmonium" in rep_cloud.instruments.unsupported_labels

    # 2. Advanced Local Profile (AST + CLAP)
    rep_adv, _ = svc.analyze_upload(
        wav_bytes,
        "groove_adv.wav",
        title="Groove Advanced",
        rights_confirmed=True,
        options=AnalysisOptions(execution_profile="local_advanced", local_files_only=True),
    )
    assert rep_adv.execution_profile == "local_advanced"
    assert rep_adv.model_telemetry["ast_loaded"] is True
    assert rep_adv.model_telemetry["clap_loaded"] is True
    assert rep_adv.embeddings.method == "clap_audio_embedding_512"
    assert rep_adv.embeddings.neural_embedding_dim == 512
    assert len(rep_adv.mood.supported_labels) == 12
    assert len(rep_adv.recommendations.recommendations) == 12


def test_unknown_class_handling_on_pure_sine_and_silence(temp_storage, sine_440_wav: bytes, silence_wav: bytes):
    svc = AudioIntelligenceService(session_id=temp_storage.session_id, config=temp_storage.config)
    opts = AnalysisOptions(execution_profile="cloud_lightweight", local_files_only=True)

    rep_sine, _ = svc.analyze_upload(sine_440_wav, "sine440.wav", options=opts)
    # AST recognizes pure 440 Hz sine as "Sine wave", so genre/mood must report unable_to_determine rather than fake music tags
    assert rep_sine.genre.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert rep_sine.mood.status == ModuleStatus.UNABLE_TO_DETERMINE

    rep_sil, _ = svc.analyze_upload(silence_wav, "silence.wav", options=opts)
    assert rep_sil.mood.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert rep_sil.genre.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert rep_sil.instruments.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert rep_sil.recommendations.status == ModuleStatus.UNABLE_TO_DETERMINE


def test_multilabel_and_instrument_no_tabla_substitution():
    # Build synthetic AST bundle where generic "Drum" is high (0.85), "Tabla" is near zero (0.01),
    # and multiple genres ("Rock music", "Electronic music") + instruments ("Guitar", "Synthesizer") fire.
    _, model, _, _ = get_ast_model(local_files_only=True)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    label2id = {v: int(k) for k, v in id2label.items()}

    probs = np.zeros((2, len(id2label)), dtype=np.float32)
    for row in probs:
        row[label2id["Music"]] = 0.92
        row[label2id["Rock music"]] = 0.65
        row[label2id["Electronic music"]] = 0.55
        row[label2id["Drum"]] = 0.85
        row[label2id["Tabla"]] = 0.01
        row[label2id["Guitar"]] = 0.72
        row[label2id["Synthesizer"]] = 0.48
        row[label2id["Exciting music"]] = 0.40
        row[label2id["Happy music"]] = 0.30

    bundle = ASTInferenceBundle(
        model_id="MIT/ast-finetuned-audioset-10-10-0.4593",
        id2label=id2label,
        label2id=label2id,
        chunk_windows=[(0.0, 10.0), (10.0, 20.0)],
        chunk_probs=probs,
        pooled_probs=probs[0],
        embedding_768=np.ones(768, dtype=np.float32) / np.sqrt(768.0),
        load_time_sec=0.01,
        inference_time_sec=0.05,
    )

    y_dummy = np.ones(16000, dtype=np.float32) * 0.1
    genre_res = analyze_genre(y_dummy, 16000, ast_bundle=bundle)
    assert "Rock" in genre_res.predicted_genres
    assert "Electronic" in genre_res.predicted_genres

    inst_res = analyze_instruments(y_dummy, 16000, ast_bundle=bundle)
    det_names = [it.label for it in inst_res.predicted_instruments]
    assert "Drums" in det_names
    assert "Guitar" in det_names
    assert "Synthesizer" in det_names
    assert "Tabla" not in det_names  # Never substitute Drum -> Tabla

    mood_res = analyze_mood(y_dummy, 16000, ast_bundle=bundle)
    assert "Energetic" in mood_res.top_moods
    assert "Happy" in mood_res.top_moods
    assert mood_res.segments[1].start_sec == 10.0 and mood_res.segments[1].end_sec == 20.0
    # Phase 3 audit: raw AudioSet labels preserved & approximate associations documented
    assert "Tender music" in mood_res.raw_model_scores
    assert "Scary music" in mood_res.raw_model_scores
    assoc_map = {a["target_mood"]: a for a in mood_res.inferred_associations}
    assert assoc_map["Happy"]["mapping_type"] == "direct_equivalent"
    assert assoc_map["Calm"]["mapping_type"] == "approximate_inferred_association"
    assert assoc_map["Mysterious"]["mapping_type"] == "approximate_inferred_association"
    assert assoc_map["Devotional"]["mapping_type"] == "approximate_inferred_association"


def test_offline_unavailability_and_partial_pipeline_failure(temp_storage, sine_440_wav: bytes, monkeypatch):
    # Force model load failure via bad model ID & local_files_only=True
    bad_cfg = AppConfig(
        temp_storage_root=temp_storage.config.temp_storage_root,
        ast_model_id="nonexistent/fake-ast-model-xyz",
        ai_local_files_only=True,
    )
    svc = AudioIntelligenceService(session_id="offline_fail_sess", config=bad_cfg)
    report, _ = svc.analyze_upload(sine_440_wav, "offline_test.wav")

    # Phase 1 & 2 DSP + acoustic baseline + heuristic recommendations still succeed cleanly!
    assert report.signal.status == ModuleStatus.COMPLETED
    assert report.quality.status == ModuleStatus.COMPLETED
    assert report.recommendations.status == ModuleStatus.COMPLETED
    assert report.embeddings.method == "acoustic_feature_baseline"
    assert report.embeddings.acoustic_baseline_dim == 34

    # AI modules gracefully report unable_to_determine without crashing pipeline
    assert report.mood.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert report.genre.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert report.instruments.status == ModuleStatus.UNABLE_TO_DETERMINE

    with pytest.raises(ModelUnavailableError):
        get_ast_model(model_id="nonexistent/fake-ast-model-xyz", local_files_only=True)
    with pytest.raises(ModelUnavailableError):
        get_clap_model(model_id="nonexistent/fake-clap-model-xyz", local_files_only=True)


def test_recommendation_consistency_high_vs_calm():
    fast_sig = SignalAnalysisResult(sample_rate=22050, duration_sec=30.0, rms_mean=0.22, rms_peak=0.8, spectral_centroid_mean_hz=2800.0)
    fast_rhy = RhythmAnalysisResult(bpm=142.0, is_ambiguous=False, stability_label="stable", onset_strength_mean=2.2)
    fast_qual = QualityAnalysisResult(dynamic_range_db=8.0, band_energy_pct={"bass": 38.0, "midrange": 42.0, "treble": 20.0})

    fast_rec = generate_recommendations(fast_sig, fast_rhy, fast_qual)
    fast_map = {r.context: r.suitability_score for r in fast_rec.recommendations}
    assert fast_map["Running"] > fast_map["Meditation"]
    assert fast_map["Workout"] > fast_map["Study"]

    calm_sig = SignalAnalysisResult(sample_rate=22050, duration_sec=30.0, rms_mean=0.05, rms_peak=0.2, spectral_centroid_mean_hz=700.0)
    calm_rhy = RhythmAnalysisResult(status=ModuleStatus.UNABLE_TO_DETERMINE, bpm=None, is_ambiguous=True, stability_label="no_clear_pulse", onset_strength_mean=0.2)
    calm_qual = QualityAnalysisResult(dynamic_range_db=16.0, band_energy_pct={"bass": 20.0, "midrange": 70.0, "treble": 10.0})

    calm_rec = generate_recommendations(calm_sig, calm_rhy, calm_qual)
    calm_map = {r.context: r.suitability_score for r in calm_rec.recommendations}
    assert calm_map["Meditation"] > calm_map["Running"]
    assert calm_map["Study"] > calm_map["Workout"]


def test_similarity_matrix_and_cosine(temp_storage, sine_440_wav: bytes, click_track_120bpm_wav: bytes):
    svc = AudioIntelligenceService(session_id=temp_storage.session_id, config=temp_storage.config)
    opts = AnalysisOptions(execution_profile="cloud_lightweight", local_files_only=True)

    rep1, _ = svc.analyze_upload(sine_440_wav, "tone_a.wav", title="Tone A", options=opts)
    rep2, _ = svc.analyze_upload(sine_440_wav, "tone_b.wav", title="Tone B", options=opts)
    rep3, _ = svc.analyze_upload(click_track_120bpm_wav, "clicks.wav", title="Clicks", options=opts)

    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    sim = svc.compute_similarity([rep1, rep2, rep3])
    assert sim["method_used"] == "ast_hidden_embedding_768"
    assert sim["matrix"][0][1] == pytest.approx(1.0, abs=1e-3)
    assert sim["matrix"][0][2] < 0.95


def test_incompatible_embedding_spaces_never_compared_directly(temp_storage, sine_440_wav: bytes):
    from core.schemas import EmbeddingBundle
    from engines.similarity_engine import IncompatibleEmbeddingSpaceError, compare_embedding_bundles

    svc = AudioIntelligenceService(session_id=temp_storage.session_id, config=temp_storage.config)
    rep_cloud, _ = svc.analyze_upload(
        sine_440_wav,
        "c.wav",
        options=AnalysisOptions(execution_profile="cloud_lightweight", local_files_only=True),
    )
    rep_adv, _ = svc.analyze_upload(
        sine_440_wav,
        "a.wav",
        options=AnalysisOptions(execution_profile="local_advanced", enable_source_separation=False, local_files_only=True),
    )

    sim_mixed = svc.compute_similarity([rep_cloud, rep_adv])
    assert sim_mixed["incompatible_spaces_detected"] is True
    assert sim_mixed["method_used"] == "acoustic_feature_baseline"

    # Two distinct models with identical dimension (512) must NOT be compared directly
    b1 = EmbeddingBundle(method="model_x", model_name="ModelA", neural_embedding_dim=512, neural_embedding=[1.0] * 512)
    b2 = EmbeddingBundle(method="model_x", model_name="ModelB", neural_embedding_dim=512, neural_embedding=[1.0] * 512)
    with pytest.raises(IncompatibleEmbeddingSpaceError):
        compare_embedding_bundles(b1, b2)
