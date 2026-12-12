"""Phase 4 tests: HDemucs source separation, SI-SDR, vocal F0/vibrato, Auto-Tune evidence, isolation & exports."""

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
from core.schemas import ModuleStatus
from engines.autotune_analysis import analyze_pitch_correction_evidence
from engines.source_separation import (
    SourceSeparationUnavailableError,
    get_separation_model,
    run_source_separation,
)
from engines.vocal_analysis import analyze_vocals, measure_vibrato_on_contour
from tests.conftest import make_wav_bytes


def _si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Scale-Invariant Signal-to-Distortion Ratio (dB) for separation evaluation."""
    n = min(len(reference), len(estimate))
    ref = reference[:n].astype(np.float64)
    est = estimate[:n].astype(np.float64)
    ref = ref - np.mean(ref)
    est = est - np.mean(est)
    ref_energy = np.sum(ref**2)
    if ref_energy < 1e-12:
        return -100.0
    alpha = np.dot(est, ref) / ref_energy
    proj = alpha * ref
    noise = est - proj
    return float(10.0 * np.log10((np.sum(proj**2) + 1e-12) / (np.sum(noise**2) + 1e-12)))


def _synth_harmonic_vocal_with_vibrato(sr: int = 22050, duration_sec: float = 3.0) -> np.ndarray:
    """Rich harmonic vocal-like signal at ~261.6 Hz with 5.5 Hz vibrato (±45 cents)."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    vib_cents = 45.0 * np.sin(2.0 * np.pi * 5.5 * t)
    inst_freq = 261.63 * (2.0 ** (vib_cents / 1200.0))
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)
    y = (
        0.45 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase)
        + 0.12 * np.sin(3.0 * phase)
        + 0.05 * np.sin(4.0 * phase)
    )
    # Add short breath-like pause at 1.4-1.6s
    y[int(1.4 * sr) : int(1.6 * sr)] *= 0.01
    return y.astype(np.float32)


def _synth_quantized_step_vocal(sr: int = 22050, duration_sec: float = 3.0) -> np.ndarray:
    """Controlled synthetic vocal-like harmonic tone with flat quantized MIDI pitches & abrupt jumps."""
    notes = [261.63, 293.66, 329.63, 392.00, 329.63, 261.63]  # C4, D4, E4, G4, E4, C4
    seg_n = int(0.5 * sr)
    parts = []
    for f0 in notes:
        t = np.linspace(0, 0.5, seg_n, endpoint=False)
        sig = 0.45 * np.sin(2 * np.pi * f0 * t) + 0.22 * np.sin(2 * np.pi * 2 * f0 * t) + 0.10 * np.sin(2 * np.pi * 3 * f0 * t)
        parts.append(sig)
    return np.concatenate(parts).astype(np.float32)


def _synth_smooth_glide_vocal(sr: int = 22050, duration_sec: float = 3.0) -> np.ndarray:
    """Controlled harmonic vocal-like tone with smooth continuous portamento + vibrato."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    base_f0 = 220.0 + 110.0 * (0.5 * (1.0 + np.sin(2 * np.pi * 0.4 * t)))
    vib_cents = 50.0 * np.sin(2.0 * np.pi * 5.2 * t)
    inst_freq = base_f0 * (2.0 ** (vib_cents / 1200.0))
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)
    return (0.45 * np.sin(phase) + 0.22 * np.sin(2 * phase) + 0.10 * np.sin(3 * phase)).astype(np.float32)


def test_hdemucs_model_loads_and_separates_synthetic_mix(temp_storage):
    model, sr_model, dev, _ = get_separation_model(device="cpu", local_files_only=True)
    assert sr_model == 44100
    assert list(model.sources) == ["drums", "bass", "other", "vocals"]

    # Create 4-second stereo mixture of synthetic harmonic vocal + low bass/kick accompaniment
    sr = 44100
    dur = 4.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    vocal_ref = (
        0.35 * np.sin(2 * np.pi * 330.0 * t)
        + 0.20 * np.sin(2 * np.pi * 660.0 * t)
        + 0.10 * np.sin(2 * np.pi * 990.0 * t)
    ).astype(np.float32)
    bass_ref = (0.30 * np.sin(2 * np.pi * 73.4 * t)).astype(np.float32)
    mix_mono = np.clip(vocal_ref + bass_ref, -0.95, 0.95).astype(np.float32)
    mix_stereo = np.stack([mix_mono, mix_mono], axis=1)

    sep_arrays = run_source_separation(
        samples=mix_stereo,
        orig_sr=sr,
        song_id="song_sep_test",
        storage=temp_storage,
        enabled=True,
        chunk_sec=10.0,
        overlap_sec=1.0,
        device="cpu",
        local_files_only=True,
    )
    res = sep_arrays.result
    assert res.status == ModuleStatus.COMPLETED
    assert set(res.stems.keys()) == {"vocals", "drums", "bass", "other", "instrumental"}
    assert "artifact" in res.artifact_warning.lower()

    for sname, s_info in res.stems.items():
        assert abs(s_info.duration_sec - dur) < 0.05
        stem_path = temp_storage.get_stem_path(s_info.stored_filename)
        assert stem_path is not None and stem_path.exists()
        data, s_sr = sf.read(str(stem_path), dtype="float32")
        assert s_sr == 44100
        assert data.shape[0] == int(dur * 44100)
        assert np.all(np.isfinite(data))

    # Verify SI-SDR metric executes cleanly on separated vocal vs reference
    sisdr_val = _si_sdr(vocal_ref, sep_arrays.vocals_mono)
    assert np.isfinite(sisdr_val)


def test_vocal_pitch_vibrato_and_segments_on_synthetic_vocal():
    sr = 22050
    y_vib = _synth_harmonic_vocal_with_vibrato(sr=sr, duration_sec=3.0)
    y_accomp = (0.12 * np.sin(2 * np.pi * 90.0 * np.linspace(0, 3.0, sr * 3, endpoint=False))).astype(np.float32)

    voc_res, raw_arrays = analyze_vocals(
        y_vocal=y_vib,
        sr=sr,
        y_accompaniment=y_accomp,
        input_source="isolated_vocal_stem",
        segment_sec=1.5,
        enabled=True,
    )
    assert voc_res.status == ModuleStatus.COMPLETED
    assert voc_res.f0_median_hz is not None
    assert abs(voc_res.f0_median_hz - 261.63) < 6.0
    assert voc_res.voiced_duration_sec > 2.0
    assert voc_res.vocal_to_accompaniment_db is not None and voc_res.vocal_to_accompaniment_db > 3.0
    assert voc_res.vibrato_rate_hz is not None and 4.0 <= voc_res.vibrato_rate_hz <= 7.0
    assert voc_res.vibrato_extent_cents is not None and voc_res.vibrato_extent_cents >= 35.0
    assert len(voc_res.segments) == 2
    assert voc_res.segments[0].start_sec == 0.0 and voc_res.segments[0].end_sec == 1.5
    assert "cannot be separated" in voc_res.backing_vocal_harmony_status.lower()


def test_pitch_correction_indicators_quantized_vs_smooth_and_gates():
    sr = 22050
    # 1. Quantized stepped tone -> "Possible evidence of pitch correction" (NEVER Strong!)
    y_quant = _synth_quantized_step_vocal(sr=sr)
    _, raw_q = analyze_vocals(y_quant, sr=sr, input_source="isolated_vocal_stem", segment_sec=1.5)
    auto_q = analyze_pitch_correction_evidence(raw_q, input_source="isolated_vocal_stem", vocal_to_accompaniment_db=10.0, segment_sec=1.5)
    assert auto_q.status == ModuleStatus.COMPLETED
    assert auto_q.evidence_category == "Possible evidence of pitch correction"
    assert auto_q.evidence_category != "Strong evidence of pitch correction"
    assert auto_q.score_type == "uncalibrated_experimental_heuristic_score"
    assert auto_q.supporting_measurements["near_12tet_grid_ratio_12c"] >= 0.70

    # 2. Smooth continuous glide + vibrato -> "No strong evidence detected"
    y_smooth = _synth_smooth_glide_vocal(sr=sr)
    _, raw_s = analyze_vocals(y_smooth, sr=sr, input_source="isolated_vocal_stem", segment_sec=1.5)
    auto_s = analyze_pitch_correction_evidence(raw_s, input_source="isolated_vocal_stem", vocal_to_accompaniment_db=10.0, segment_sec=1.5)
    assert auto_s.status == ModuleStatus.COMPLETED
    assert auto_s.evidence_category == "No strong evidence detected"

    # 3. Full-mix fallback (non-isolated) -> MUST return "Unable to determine"
    auto_mix = analyze_pitch_correction_evidence(raw_q, input_source="full_mix_fallback")
    assert auto_mix.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert auto_mix.evidence_category == "Unable to determine"


def test_silence_noise_and_duration_limit_rejection(temp_storage):
    sr = 22050
    # Silence
    voc_sil, raw_sil = analyze_vocals(np.zeros(sr * 2, dtype=np.float32), sr=sr, input_source="isolated_vocal_stem")
    assert voc_sil.status == ModuleStatus.UNABLE_TO_DETERMINE
    auto_sil = analyze_pitch_correction_evidence(raw_sil, input_source="isolated_vocal_stem")
    assert auto_sil.evidence_category == "Unable to determine"

    # Pure white noise -> unvoiced / unable to determine
    rng = np.random.default_rng(42)
    noise = (0.2 * rng.standard_normal(sr * 2)).astype(np.float32)
    voc_noise, raw_noise = analyze_vocals(noise, sr=sr, input_source="isolated_vocal_stem")
    assert voc_noise.status == ModuleStatus.UNABLE_TO_DETERMINE

    # Duration limit exceeded in source separation
    long_arr = np.ones((sr * 5, 2), dtype=np.float32) * 0.1
    sep_lim = run_source_separation(long_arr, sr, "s_long", temp_storage, enabled=True, max_duration_sec=2)
    assert sep_lim.result.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert "exceeds" in (sep_lim.result.unable_to_determine_reason or "").lower()


def test_separation_failure_fallback_and_stem_cleanup_isolation(tmp_path: Path, monkeypatch):
    # Force HDemucs unavailable -> pipeline must still return Phase 1-3 + full-mix vocal fallback
    import engines.source_separation as sep_mod

    def _fail_get_model(*_a, **_kw):
        raise SourceSeparationUnavailableError("Simulated offline separation failure")

    monkeypatch.setattr(sep_mod, "get_separation_model", _fail_get_model)

    cfg = AppConfig(temp_storage_root=tmp_path / "sessions")
    svc_a = AudioIntelligenceService(session_id="sess_p4_a", config=cfg)
    svc_b = AudioIntelligenceService(session_id="sess_p4_b", config=cfg)

    wav_bytes = make_wav_bytes(_synth_harmonic_vocal_with_vibrato(sr=22050, duration_sec=2.0), sr=22050)
    opts = AnalysisOptions(
        execution_profile="cloud_lightweight",
        enable_mood=False,
        enable_genre=False,
        enable_instruments=False,
        enable_embeddings=False,
        enable_source_separation=True,
        enable_vocal_analysis=True,
    )
    rep, orig_path = svc_a.analyze_upload(wav_bytes, "vox.wav", options=opts)
    assert rep.signal.status == ModuleStatus.COMPLETED
    assert rep.source_separation.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert rep.vocal_intelligence.input_source == "full_mix_fallback"
    assert rep.autotune.evidence_category == "Unable to determine"

    # Session B cannot read Session A files
    assert svc_b.storage.get_file_path(rep.metadata.stored_filename) is None

    # Restore real model and run on-demand Phase 4 stem separation + verify export & deletion
    monkeypatch.undo()
    rep2 = svc_a.run_vocal_on_existing(
        rep,
        orig_path,
        options=AnalysisOptions(enable_source_separation=True, local_files_only=True, unload_separation_after=True),
    )
    assert rep2.source_separation.status == ModuleStatus.COMPLETED
    assert "vocals" in rep2.source_separation.stems
    stem_key = rep2.source_separation.stems["vocals"].stored_filename
    assert svc_a.storage.get_stem_path(stem_key).exists()
    assert svc_b.storage.get_stem_path(stem_key) is None

    # Exports match & never expose local OS paths
    json_str = svc_a.export_json(rep2, include_arrays=False)
    assert str(tmp_path) not in json_str
    parsed = json.loads(json_str)
    assert parsed["source_separation"]["status"] == "completed"
    assert parsed["vocal_intelligence"]["input_source"] == "isolated_vocal_stem"
    assert parsed["autotune"]["evidence_category"] == rep2.autotune.evidence_category

    csv_str = svc_a.export_csv(rep2)
    df = pd.read_csv(io.StringIO(csv_str))
    kv = dict(zip(df["metric"], df["value"]))
    assert kv["vocal_input_source"] == "isolated_vocal_stem"
    assert kv["autotune_evidence_category"] == rep2.autotune.evidence_category

    # Deleting song deletes BOTH original upload and separated stems
    deleted = svc_a.delete_song_artifacts(rep2.metadata.stored_filename, song_id=rep2.metadata.song_id)
    assert deleted is True
    assert not orig_path.exists()
    assert svc_a.storage.get_stem_path(stem_key) is None
