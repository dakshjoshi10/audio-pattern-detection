"""Phase 7 automated tests: Wellness research catalog, evidence grading, Raag uncertainty,
listening-context suitability, private library recommendations, CSV/JSON exports, and Phase 6 audit fixes."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from backend.services import AudioIntelligenceService
from core.config import AppConfig
from core.pipeline import AnalysisOptions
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
    RaagCandidateItem,
    RaagIntelligenceResult,
    RecommendationResult,
    RhythmAnalysisResult,
    SignalAnalysisResult,
    TonicEstimationResult,
    TranscriptSegment,
    UserListeningPreferences,
)
from engines.evidence_evaluation import (
    LEVEL_A,
    LEVEL_B,
    LEVEL_C,
    LEVEL_D,
    VALID_EVIDENCE_LEVELS,
    evaluate_claim_evidence,
    get_evidence_taxonomy_definitions,
)
from engines.lyrics_extraction import extract_lyrics
from engines.pakad_matching import load_raag_catalog
from engines.translation import translate_lyrics
from engines.wellness_engine import (
    analyze_wellness,
    load_wellness_research_catalog,
    lookup_raag_wellness,
    recommend_from_library,
)


def _build_synthetic_report(
    song_id: str,
    title: str,
    bpm: float,
    rms: float,
    lufs: float,
    centroid: float,
    raag_id: str | None = None,
    raag_name: str | None = None,
    tradition: str = "Hindustani",
    tonic_rel: float = 0.72,
    raag_status: ModuleStatus = ModuleStatus.DISABLED,
) -> AnalysisReport:
    meta = AudioMetadata(
        song_id=song_id,
        original_filename=f"{song_id}.wav",
        stored_filename=f"{song_id}.wav",
        title=title,
        format="wav",
        mime_type="audio/wav",
        duration_sec=120.0,
        sample_rate=22050,
        channels=1,
        file_size_bytes=1024000,
        sha256="0" * 64,
        uploaded_at="2026-12-12T00:00:00Z",
        rights_confirmed=True,
    )
    sig = SignalAnalysisResult(
        sample_rate=22050,
        duration_sec=120.0,
        rms_mean=rms,
        rms_peak=max(rms * 1.4, 0.05),
        spectral_centroid_mean_hz=centroid,
        spectral_bandwidth_mean_hz=900.0,
        spectral_rolloff_mean_hz=centroid * 1.8,
        zcr_mean=0.05,
    )
    rhy = RhythmAnalysisResult(
        status=ModuleStatus.COMPLETED,
        bpm=bpm,
        stability_label="Steady",
    )
    qual = QualityAnalysisResult(
        dynamic_range_db=14.0,
        lufs_integrated=lufs,
        clipping_detected=False,
        technical_quality_index=85.0,
        band_energy_pct={"bass": 40.0, "midrange": 45.0, "treble": 15.0},
    )
    raag = RaagIntelligenceResult(
        status=raag_status,
        display_status="Experimental candidate" if raag_status == ModuleStatus.PARTIAL else "Disabled",
        tonic=TonicEstimationResult(
            status=ModuleStatus.COMPLETED if raag_id else ModuleStatus.UNABLE_TO_DETERMINE,
            estimated_tonic_hz=146.83 if raag_id else None,
            reliability_score=tonic_rel,
            manual_override_used=False,
        ),
        primary_candidate=(
            RaagCandidateItem(raag_id=raag_id, name_en=raag_name or raag_id, tradition=tradition, score=0.58)
            if raag_id
            else None
        ),
    )
    return AnalysisReport(
        job_id=f"job_{song_id}",
        created_at="2026-12-12T00:00:00Z",
        pipeline_version="0.7.0-phase7",
        metadata=meta,
        signal=sig,
        rhythm=rhy,
        pitch=PitchAnalysisResult(status=ModuleStatus.COMPLETED, estimated_key="C major"),
        quality=qual,
        mood=MoodAnalysisResult(status=ModuleStatus.DISABLED, display_status="Disabled"),
        genre=GenreAnalysisResult(status=ModuleStatus.DISABLED, display_status="Disabled"),
        instruments=InstrumentAnalysisResult(status=ModuleStatus.DISABLED, display_status="Disabled"),
        recommendations=RecommendationResult(status=ModuleStatus.DISABLED, display_status="Disabled"),
        embeddings=EmbeddingBundle(status=ModuleStatus.DISABLED),
        raag_intelligence=raag,
    )


def test_wellness_research_catalog_integrity_and_citations():
    cat = load_wellness_research_catalog()
    refs = cat.get("research_references", [])
    assert len(refs) >= 15
    assert "does not provide medical diagnosis" in cat["medical_safety_statement"].lower()

    ref_ids = set()
    for ref in refs:
        assert ref["id"] not in ref_ids
        ref_ids.add(ref["id"])
        assert ref["title"]
        assert ref["authors"]
        assert isinstance(ref["publication_year"], int)
        assert ref.get("doi") or ref.get("source_url")
        assert ref["source_url"].startswith("https://")
        assert ref["evidence_category"] in VALID_EVIDENCE_LEVELS
        assert ref["verification_status"] in {"verified_pubmed_crossref", "verified_crossref"}

    # Every Raag link must resolve to a valid Raag catalog ID and valid research reference ID
    raag_ids = {r["raag_id"] for r in load_raag_catalog().get("raags", [])}
    for rid, link in cat.get("raag_research_links", {}).items():
        assert rid in raag_ids
        assert len(link["research_ids"]) >= 1
        for ref_id in link["research_ids"]:
            assert ref_id in ref_ids


def test_evidence_classification_levels_and_claim_downgrades():
    defs = get_evidence_taxonomy_definitions()
    assert len(defs) == 4
    cat = load_wellness_research_catalog()
    by_id = {r["id"]: r for r in cat["research_references"]}

    # Level A clinical music therapy by trained music therapist (R02) downgrades to Level D for passive listening
    r02_passive = evaluate_claim_evidence(by_id["R02"], requested_context="Relaxation")
    assert r02_passive["base_study_level"] == LEVEL_A
    assert r02_passive["effective_level"] == LEVEL_D
    assert r02_passive["downgraded"] is True

    # Null meta-analysis (R8) stays Level D
    r08_eval = evaluate_claim_evidence(by_id["R8"], requested_context="Relaxation")
    assert r08_eval["effective_level"] == LEVEL_D

    # Disease-treatment clinical claim request always downgrades to Level D even on Level A studies (R01)
    r01_cure = evaluate_claim_evidence(by_id["R01"], requested_context="Relaxation", clinical_claim_requested=True)
    assert r01_cure["effective_level"] == LEVEL_D

    # Context mismatch (surgical study R05 applied to Exercise) downgrades to Level D
    r05_mismatch = evaluate_claim_evidence(by_id["R05"], requested_context="Exercise")
    assert r05_mismatch["effective_level"] == LEVEL_D

    # Level A matching context (R07 Exercise meta-analysis on Exercise) stays Level A
    r07_match = evaluate_claim_evidence(by_id["R07"], requested_context="Exercise")
    assert r07_match["effective_level"] == LEVEL_A

    # Level B pilot stays Level B
    r09_match = evaluate_claim_evidence(by_id["R9"], requested_context="Relaxation")
    assert r09_match["effective_level"] == LEVEL_B

    # Traditional Level C never upgrades to Level A/B
    trad_eval = evaluate_claim_evidence({"id": "TRAD_HINDUSTANI", "evidence_category": LEVEL_C}, requested_context="Meditation")
    assert trad_eval["effective_level"] == LEVEL_C


def test_raag_wellness_unstudied_vs_conditional_and_low_tonic_suppression():
    cat = load_wellness_research_catalog()
    raag_entries = {r["raag_id"]: r for r in load_raag_catalog().get("raags", [])}

    # Unstudied Raag must explicitly state Insufficient verified research evidence
    yaman_res = lookup_raag_wellness(raag_entries["h_yaman"], cat)
    assert yaman_res["scientific_status"] == "Insufficient verified research evidence"
    assert yaman_res["research_ids"] == []

    # Studied Raag (h_bhairavi) with strong tonic reliability links conditionally to R9 & R8
    good_bhairavi = _build_synthetic_report(
        song_id="bh1",
        title="Bhairavi Test",
        bpm=72.0,
        rms=0.06,
        lufs=-20.0,
        centroid=900.0,
        raag_id="h_bhairavi",
        raag_name="Bhairavi",
        tonic_rel=0.78,
        raag_status=ModuleStatus.PARTIAL,
    )
    w_good = analyze_wellness(good_bhairavi)
    assert len(w_good.raag_associations) == 1
    assert w_good.raag_associations[0].is_conditional is True
    assert "R9" in w_good.raag_associations[0].research_ids

    # Low tonic reliability (< 0.35) MUST suppress Raag wellness links
    weak_bhairavi = _build_synthetic_report(
        song_id="bh2",
        title="Weak Sa Bhairavi",
        bpm=72.0,
        rms=0.06,
        lufs=-20.0,
        centroid=900.0,
        raag_id="h_bhairavi",
        raag_name="Bhairavi",
        tonic_rel=0.18,
        raag_status=ModuleStatus.PARTIAL,
    )
    w_weak = analyze_wellness(weak_bhairavi)
    assert w_weak.raag_associations == []
    assert any("low tonic (Sa) reliability" in msg for msg in w_weak.missing_information)


def test_listening_context_suitability_and_silence_rejection(temp_storage, silence_wav: bytes):
    # Calm slow signal -> Relaxation & Meditation score higher than Exercise
    calm_report = _build_synthetic_report("calm", "Calm Acoustic", bpm=64.0, rms=0.04, lufs=-23.0, centroid=750.0)
    w_calm = analyze_wellness(calm_report)
    scores_calm = {c.context: c.suitability_score for c in w_calm.listening_contexts}
    assert scores_calm["Relaxation"] > scores_calm["Exercise"]
    assert scores_calm["Sleep preparation"] > scores_calm["Exercise"]
    assert all(c.score_type == "uncalibrated_heuristic_listening_context_suitability_score" for c in w_calm.listening_contexts)

    # Energetic fast signal -> Exercise scores higher than Sleep preparation
    fast_report = _build_synthetic_report("fast", "Fast Workout", bpm=136.0, rms=0.22, lufs=-10.0, centroid=2600.0)
    w_fast = analyze_wellness(fast_report)
    scores_fast = {c.context: c.suitability_score for c in w_fast.listening_contexts}
    assert scores_fast["Exercise"] > scores_fast["Sleep preparation"]

    # Missing AI modules reported cleanly in missing_information
    assert any("Acoustic Mood AI" in item for item in w_calm.missing_information)

    # Silent audio must return Unable to determine
    svc = AudioIntelligenceService(session_id=temp_storage.session_id, config=temp_storage.config)
    opts = AnalysisOptions(execution_profile="cloud_lightweight", local_files_only=True, enable_wellness=True)
    rep_sil, _ = svc.analyze_upload(silence_wav, "silence.wav", rights_confirmed=True, options=opts)
    assert rep_sil.wellness_intelligence.status == ModuleStatus.UNABLE_TO_DETERMINE
    assert "silent" in rep_sil.wellness_intelligence.display_status.lower()


def test_private_library_recommendations_and_preferences():
    # Empty library -> empty list (no invented external tracks)
    assert recommend_from_library({}, target_context="Relaxation") == []

    calm = _build_synthetic_report("calm_1", "Evening Drone", bpm=62.0, rms=0.04, lufs=-22.0, centroid=700.0)
    fast = _build_synthetic_report("fast_1", "Cardio Beat", bpm=138.0, rms=0.24, lufs=-9.5, centroid=2800.0)
    library = {"calm_1": calm, "fast_1": fast}

    prefs_relax = UserListeningPreferences(preferred_context="Relaxation", preferred_energy="low", tempo_max_bpm=85.0)
    ranked_relax = recommend_from_library(library, target_context="Relaxation", preferences=prefs_relax)
    assert len(ranked_relax) == 2
    assert ranked_relax[0].song_id == "calm_1"
    assert ranked_relax[0].suitability_score > ranked_relax[1].suitability_score

    prefs_ex = UserListeningPreferences(preferred_context="Exercise", preferred_energy="high", tempo_min_bpm=115.0)
    ranked_ex = recommend_from_library(library, target_context="Exercise", preferences=prefs_ex)
    assert ranked_ex[0].song_id == "fast_1"


def test_wellness_safety_exports_and_session_isolation(tmp_path: Path, sine_440_wav: bytes):
    cfg = AppConfig(temp_storage_root=tmp_path / "sessions")
    svc_a = AudioIntelligenceService(session_id="sess_a", config=cfg)
    svc_b = AudioIntelligenceService(session_id="sess_b", config=cfg)

    opts = AnalysisOptions(
        execution_profile="cloud_lightweight",
        local_files_only=True,
        enable_mood=False,
        enable_genre=False,
        enable_instruments=False,
        enable_embeddings=False,
        enable_wellness=True,
    )
    rep_a, path_a = svc_a.analyze_upload(sine_440_wav, "=CMD_INJECT.wav", title="=2+2", rights_confirmed=True, options=opts)

    w = rep_a.wellness_intelligence
    assert w.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}
    joined_text = json.dumps(w.model_dump(mode="json")).lower()
    # Zero disease cure/prescription claims
    assert "cures " not in joined_text
    assert "prescribe" not in joined_text
    assert "does not provide medical diagnosis" in w.disclaimer.lower()

    # JSON & CSV export consistency + formula injection safety
    parsed = json.loads(svc_a.export_json(rep_a, include_arrays=False))
    assert parsed["wellness_intelligence"]["display_status"] == w.display_status
    csv_str = svc_a.export_csv(rep_a)
    df = pd.read_csv(io.StringIO(csv_str))
    kv = dict(zip(df["metric"], df["value"]))
    assert kv["wellness_status"] == w.display_status
    assert str(kv["title"]).startswith("'=")
    assert "does not provide medical diagnosis" in str(kv["wellness_disclaimer"]).lower()

    # Re-running wellness independently preserves Phase 1-6 values
    updated = svc_a.run_wellness_on_existing(rep_a, preferences=UserListeningPreferences(preferred_context="Meditation"))
    assert updated.metadata.song_id == rep_a.metadata.song_id
    assert updated.rhythm.bpm == rep_a.rhythm.bpm

    # Session B isolation
    assert svc_b.storage.get_file_path(rep_a.metadata.stored_filename) is None
    assert svc_b.delete_song_artifacts(rep_a.metadata.stored_filename) is False
    assert svc_a.delete_song_artifacts(rep_a.metadata.stored_filename) is True
    assert not path_a.exists()


def test_phase6_audit_forced_language_and_noncommercial_policy(monkeypatch, tmp_path: Path):
    # 1. Non-commercial policy toggle disables NLLB-200 cleanly without failing
    dummy_lyrics = LyricsTranscriptionResult(
        status=ModuleStatus.COMPLETED,
        display_status="Completed",
        active_segments=[TranscriptSegment(segment_id=1, start_sec=0.0, end_sec=3.0, text="Hello world", language="en")],
        full_text="Hello world",
    )
    trans_disabled = translate_lyrics(dummy_lyrics, target_language="hi", allow_noncommercial=False, local_files_only=True)
    assert trans_disabled.status == ModuleStatus.DISABLED
    assert "non-commercial" in trans_disabled.display_status.lower()

    # 2. Manual forced language must NOT emit fake language_probability=1.0
    sr = 16000
    t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
    # Time-varying vibrato + syllable envelope + soft fricative noise so static-tone gate passes
    f0 = 210.0 + 35.0 * np.sin(2.0 * np.pi * 3.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    env = 0.5 + 0.45 * np.sin(2.0 * np.pi * 4.5 * t)
    rng = np.random.default_rng(7)
    y = (env * (0.28 * np.sin(phase) + 0.14 * np.sin(2.0 * phase)) + 0.04 * rng.normal(0.0, 1.0, len(t))).astype(np.float32)

    class _FakeSeg:
        text = "नमस्ते दुनिया"
        start = 0.0
        end = 1.4
        avg_logprob = -0.35
        no_speech_prob = 0.05
        compression_ratio = 1.1
        words = []

    class _FakeModel:
        def transcribe(self, *args, **kwargs):
            return iter([_FakeSeg()]), SimpleNamespace(language="hi", language_probability=1.0)

    import engines.lyrics_extraction as le
    monkeypatch.setattr(le, "_get_whisper_model", lambda **kwargs: (_FakeModel(), 0.01))
    res = extract_lyrics(
        y_mono=y,
        sr=sr,
        language_hint="hi",
        model_choice="base",
        vocal_activity_ratio=0.85,
        local_files_only=True,
    )
    assert res.language_probability is None
    assert res.quality_indicators.get("language_selection_mode") == "manual_forced"
