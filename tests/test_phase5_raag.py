"""Phase 5 automated tests: tonic estimation, transposition invariance, Swara, Pakad DTW, segmentation, open-set rejection."""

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
from engines.melody_extraction import extract_predominant_melody
from engines.pakad_matching import load_raag_catalog, match_raag_phrases, subsequence_dtw_distance
from engines.raag_classifier import classify_raag_reference_based
from engines.raag_detection import analyze_raag
from engines.raag_features import FEATURE_NAMES, extract_raag_feature_vector
from engines.swara_analysis import SWARA_LABELS, analyze_swaras
from engines.tonic_estimation import estimate_tonic
from tests.conftest import make_wav_bytes
from training.evaluate_raag_model import evaluate_raag_model
from training.prepare_raag_dataset import build_feature_table_from_manifest
from training.train_raag_baseline import train_baseline_classifier


def _synth_raag_phrase_signal(
    tonic_hz: float,
    semitone_seq: list[int],
    note_dur_sec: float = 0.45,
    sr: int = 22050,
    with_drone: bool = True,
    with_percussion: bool = False,
) -> np.ndarray:
    """Synthesize a clean melodic phrase with optional Sa-Pa drone and drum pulses (for mathematical tests only)."""
    parts = []
    for semi in semitone_seq:
        f0 = tonic_hz * (2.0 ** (semi / 12.0))
        t = np.linspace(0, note_dur_sec, int(sr * note_dur_sec), endpoint=False)
        env = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (note_dur_sec - t) / 0.03)
        tone = env * (
            0.40 * np.sin(2 * np.pi * f0 * t)
            + 0.22 * np.sin(2 * np.pi * 2 * f0 * t)
            + 0.10 * np.sin(2 * np.pi * 3 * f0 * t)
        )
        parts.append(tone)
    mel = np.concatenate(parts).astype(np.float32)

    t_all = np.linspace(0, len(mel) / float(sr), len(mel), endpoint=False)
    out = mel.copy()
    if with_drone:
        sa = tonic_hz
        pa = tonic_hz * 1.5
        drone = 0.14 * np.sin(2 * np.pi * sa * t_all) + 0.09 * np.sin(2 * np.pi * pa * t_all) + 0.05 * np.sin(2 * np.pi * 2 * sa * t_all)
        out = out + drone.astype(np.float32)
    if with_percussion:
        for bt in np.arange(0.2, len(mel) / float(sr) - 0.1, 0.5):
            idx = int(bt * sr)
            nk = min(int(0.05 * sr), len(out) - idx)
            tk = np.linspace(0, 0.05, nk, endpoint=False)
            out[idx : idx + nk] += (0.35 * np.sin(2 * np.pi * 110.0 * tk) * np.exp(-tk * 50.0)).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = out * (0.95 / peak)
    return out


def test_reference_catalog_integrity_and_tradition_separation():
    cat = load_raag_catalog()
    raags = cat["raags"]
    h_raags = [r for r in raags if r["tradition"] == "Hindustani"]
    c_raags = [r for r in raags if r["tradition"] == "Carnatic"]
    assert len(h_raags) == 20
    assert len(c_raags) == 20
    assert len({r["raag_id"] for r in raags}) == 40

    # Same-name Raags must be distinct entries and Carnatic entries must not force Hindustani Vadi/Samvadi
    bhairavi_h = next(r for r in raags if r["raag_id"] == "h_bhairavi")
    bhairavi_c = next(r for r in raags if r["raag_id"] == "c_bhairavi")
    assert bhairavi_h["swara_indices"] != bhairavi_c["swara_indices"]
    for cr in c_raags:
        assert "vadi" not in cr.get("important_notes", {})


def test_tonic_estimation_and_manual_override():
    # Sa = 130.81 Hz (C3)
    seq = [0, 2, 4, 6, 7, 6, 4, 2, 0]
    y_c3 = _synth_raag_phrase_signal(130.81, seq, note_dur_sec=0.5, with_drone=True)
    mel_res, raw_mel = extract_predominant_melody(y_c3, 22050, source_mode="hpss_harmonic")
    assert mel_res.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}

    t_res = estimate_tonic(y_c3, 22050, f0_hz=raw_mel["f0"], voiced_mask=raw_mel["voiced_mask"])
    assert t_res.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}
    assert t_res.estimated_tonic_hz is not None
    # Allow exact C3 (~130.8 Hz) or octave C4 (~261.6 Hz) within 5%
    assert abs(t_res.estimated_tonic_hz - 130.81) <= 5.0 or abs(t_res.estimated_tonic_hz - 261.63) <= 8.0

    # Manual override Hz & Note
    m_hz = estimate_tonic(y_c3, 22050, manual_tonic_hz=146.83)
    assert m_hz.manual_override_used is True and m_hz.estimated_tonic_hz == 146.83
    m_note = estimate_tonic(y_c3, 22050, manual_tonic_note="G3")
    assert m_note.manual_override_used is True and abs(m_note.estimated_tonic_hz - 196.0) < 1.0


def test_tonic_transposition_invariance_and_swara_conversion():
    # Yaman-like phrase: N.(-1->11) R(2) G(4) M(6) G(4) R(2) S(0) P(7) M(6) G(4) R(2) S(0)
    yaman_seq = [-1, 2, 4, 6, 4, 2, 0, 4, 6, 9, 11, 9, 7, 6, 4, 2, 0]

    y_c3 = _synth_raag_phrase_signal(130.81, yaman_seq, note_dur_sec=0.4)
    y_g3 = _synth_raag_phrase_signal(196.00, yaman_seq, note_dur_sec=0.4)

    res_c3 = analyze_raag(y_c3, 22050, manual_tonic_hz=130.81, tradition_filter="Hindustani")
    res_g3 = analyze_raag(y_g3, 22050, manual_tonic_hz=196.00, tradition_filter="Hindustani")

    assert res_c3.swara.status == ModuleStatus.COMPLETED
    assert res_g3.swara.status == ModuleStatus.COMPLETED
    assert res_c3.primary_candidate is not None and res_g3.primary_candidate is not None
    # Both transposed renderings must identify the same top candidate (Yaman)
    assert res_c3.primary_candidate.raag_id == "h_yaman"
    assert res_g3.primary_candidate.raag_id == "h_yaman"
    assert res_c3.swara.swara_occupancy_pct["G"] > 10.0
    assert res_c3.swara.swara_occupancy_pct["M"] > 10.0
    assert res_c3.swara.ascending_transitions > 0 and res_c3.swara.descending_transitions > 0


def test_pakad_dtw_speed_invariance():
    # Slow/stretched vs compact Yaman phrase [11, 2, 4, 6, 4, 2, 0]
    pattern = [11, 2, 4, 6, 4, 2, 0]
    stretched_seq = [0, 11, 11, 2, 4, 4, 6, 4, 2, 2, 0, 7]
    sim, st_i, ed_i = subsequence_dtw_distance(pattern, stretched_seq)
    assert sim >= 0.85
    assert st_i <= 2 and ed_i >= 9


def test_instrumental_melody_and_open_set_rejections(silence_wav: bytes, sine_440_wav: bytes):
    # 1. Instrumental melody + percussion (Bhairav-like scale with drum hits)
    bhairav_seq = [0, 1, 4, 5, 7, 8, 7, 5, 4, 1, 0, 8, 7, 5, 4, 1, 0]
    y_inst = _synth_raag_phrase_signal(146.83, bhairav_seq, note_dur_sec=0.4, with_drone=False, with_percussion=True)
    res_inst = analyze_raag(y_inst, 22050, manual_tonic_hz=146.83, melody_source="hpss_harmonic", tradition_filter="Hindustani")
    assert res_inst.melody.source_used == "original_hpss_harmonic"
    assert res_inst.primary_candidate is not None
    assert res_inst.primary_candidate.raag_id == "h_bhairav"

    # 2. Silence -> unable to determine
    res_sil = analyze_raag(np.zeros(22050 * 2, dtype=np.float32), 22050)
    assert res_sil.status == ModuleStatus.UNABLE_TO_DETERMINE

    # 3. White noise -> unable to determine
    noise = (0.2 * np.random.default_rng(7).standard_normal(22050 * 3)).astype(np.float32)
    res_noise = analyze_raag(noise, 22050)
    assert res_noise.status == ModuleStatus.UNABLE_TO_DETERMINE

    # 4. Monotonous single 440 Hz tone -> insufficient melodic evidence
    y_sine, sr_s = sf.read(io.BytesIO(sine_440_wav), dtype="float32")
    res_sine = analyze_raag(y_sine, sr_s, manual_tonic_hz=440.0)
    assert res_sine.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert res_sine.recognition_outcome == "insufficient_melodic_evidence"

    # 5. Chromatic 12-tone saturation (non-Raag atonal sequence) -> rejected cleanly
    chromatic_seq = list(range(12)) + list(reversed(range(12)))
    y_chrom = _synth_raag_phrase_signal(130.81, chromatic_seq, note_dur_sec=0.35, with_drone=False)
    res_chrom = analyze_raag(y_chrom, 22050, manual_tonic_hz=130.81)
    assert res_chrom.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert res_chrom.recognition_outcome == "non_raag_or_unknown"


def test_multiple_raag_segmentation_and_pipeline_exports(tmp_path: Path):
    # Synthesize 24s two-section track: 0-12s Yaman, 12-24s Malkauns
    y_yaman = _synth_raag_phrase_signal(130.81, [-1, 2, 4, 6, 4, 2, 0, 4, 6, 9, 11, 9, 7, 6, 4, 2, 0] * 2, note_dur_sec=0.35)
    y_malk = _synth_raag_phrase_signal(130.81, [0, 3, 5, 8, 10, 8, 5, 3, 0, 5, 3, 5, 8, 10, 8, 5, 3, 0] * 2, note_dur_sec=0.35)
    combined = np.concatenate([y_yaman[: 22050 * 12], y_malk[: 22050 * 12]]).astype(np.float32)
    wav_bytes = make_wav_bytes(combined, sr=22050)

    cfg = AppConfig(temp_storage_root=tmp_path / "sessions")
    svc = AudioIntelligenceService("raag_sess_1", config=cfg)
    opts = AnalysisOptions(
        execution_profile="cloud_lightweight",
        enable_mood=False,
        enable_genre=False,
        enable_instruments=False,
        enable_embeddings=False,
        enable_source_separation=False,
        enable_vocal_analysis=False,
        enable_raag=True,
        raag_tradition_filter="Hindustani",
        manual_tonic_hz=130.81,
        raag_window_sec=10.0,
        raag_hop_sec=5.0,
    )
    rep, orig_path = svc.analyze_upload(wav_bytes, "multi_raag_test.wav", options=opts)
    assert rep.raag_intelligence.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}
    assert len(rep.raag_intelligence.segments) >= 2
    assert rep.raag_intelligence.segments[0].start_sec == 0.0
    assert rep.raag_intelligence.segments[-1].end_sec <= 24.5

    # Export consistency (JSON & CSV)
    j_str = svc.export_json(rep, include_arrays=False)
    parsed = json.loads(j_str)
    assert parsed["raag_intelligence"]["tonic"]["estimated_tonic_hz"] == 130.81
    assert len(parsed["raag_intelligence"]["segments"]) == len(rep.raag_intelligence.segments)

    c_str = svc.export_csv(rep)
    df = pd.read_csv(io.StringIO(c_str))
    kv = dict(zip(df["metric"], df["value"]))
    assert float(kv["raag_tonic_hz"]) == 130.81
    assert str(kv["raag_status"]) == rep.raag_intelligence.display_status

    # On-demand rerun with Carnatic filter does not crash and updates report
    rep_c = svc.run_raag_on_existing(
        rep,
        orig_path,
        options=AnalysisOptions(raag_tradition_filter="Carnatic", manual_tonic_hz=130.81),
    )
    assert rep_c.raag_intelligence.tradition_filter == "Carnatic"


def test_supervised_training_pipeline_end_to_end_smoke(tmp_path: Path):
    """Verify dataset prep, artist-disjoint split, training, and evaluation scripts run cleanly."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    records = []
    specs = [
        ("r1", "art1", "h_yaman", [-1, 2, 4, 6, 4, 2, 0, 4, 6, 9, 11, 7, 6, 4, 2, 0]),
        ("r2", "art2", "h_yaman", [0, 2, 4, 6, 7, 9, 11, 9, 7, 6, 4, 2, 0]),
        ("r3", "art3", "h_yaman", [-1, 2, 4, 6, 9, 11, 9, 7, 6, 4, 2, 0]),
        ("r4", "art4", "h_malkauns", [0, 3, 5, 8, 10, 8, 5, 3, 0, 5, 8, 5, 3, 0]),
        ("r5", "art5", "h_malkauns", [0, 3, 5, 3, 5, 8, 10, 8, 5, 3, 0]),
        ("r6", "art6", "h_malkauns", [10, 0, 3, 5, 8, 10, 8, 5, 3, 0]),
    ]
    for rid, art, r_id, seq in specs:
        y = _synth_raag_phrase_signal(130.81, seq, note_dur_sec=0.35)
        p = audio_dir / f"{rid}.wav"
        sf.write(str(p), y, 22050)
        records.append(
            {
                "recording_id": rid,
                "audio_path": str(p),
                "raag_id": r_id,
                "tradition": "Hindustani",
                "artist_id": art,
                "tonic_hz": 130.81,
                "license": "synthetic_unit_test",
            }
        )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(records).to_csv(manifest, index=False)

    prep_dir = tmp_path / "prepared"
    feat_csv = build_feature_table_from_manifest(manifest, prep_dir, seed=42, test_size=0.33, val_size=0.17)
    assert feat_csv.exists()
    df_feat = pd.read_csv(feat_csv)
    assert set(FEATURE_NAMES).issubset(df_feat.columns)
    # Artist disjoint check
    train_arts = set(df_feat[df_feat["split"] == "train"]["artist_id"])
    test_arts = set(df_feat[df_feat["split"] == "test"]["artist_id"])
    assert train_arts.isdisjoint(test_arts)

    model_dir = tmp_path / "models"
    model_path = train_baseline_classifier(feat_csv, model_dir, tradition="Hindustani", model_type="random_forest", seed=42)
    assert model_path.exists()
    eval_res = evaluate_raag_model(feat_csv, model_path, tradition="Hindustani", split="test")
    assert "top1_accuracy" in eval_res and "macro_f1" in eval_res and "confusion_matrix" in eval_res
