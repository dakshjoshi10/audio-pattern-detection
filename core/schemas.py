"""Structured Pydantic data schemas for Phase 1-4 audio analysis and future AI modules."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class ModuleStatus(str, Enum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    NOT_CONFIGURED = "not_configured"
    DISABLED = "disabled"
    UNABLE_TO_DETERMINE = "unable_to_determine"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


class AudioMetadata(BaseModel):
    song_id: str
    title: str
    original_filename: str
    stored_filename: str
    format: str
    mime_type: str
    file_size_bytes: int
    duration_sec: float
    sample_rate: int
    channels: int
    bit_depth: Optional[int] = None
    codec: Optional[str] = None
    decoder_used: str = "unknown"
    sha256: str
    uploaded_at: str
    rights_confirmed: bool = False


class SignalAnalysisResult(BaseModel):
    status: ModuleStatus = ModuleStatus.COMPLETED
    sample_rate: int
    duration_sec: float
    waveform_times_sec: list[float] = Field(default_factory=list)
    waveform_amplitude: list[float] = Field(default_factory=list)
    waveform_rms_envelope: list[float] = Field(default_factory=list)
    waveform_envelope_times_sec: list[float] = Field(default_factory=list)
    spectrogram_times_sec: list[float] = Field(default_factory=list)
    spectrogram_freqs_hz: list[float] = Field(default_factory=list)
    spectrogram_db: list[list[float]] = Field(default_factory=list)
    fft_freqs_hz: list[float] = Field(default_factory=list)
    fft_magnitude_db: list[float] = Field(default_factory=list)
    dominant_frequencies: list[dict[str, float]] = Field(default_factory=list)
    dominant_region_summary: str = ""
    rms_mean: float = 0.0
    rms_peak: float = 0.0
    rms_timeline: list[float] = Field(default_factory=list)
    rms_times_sec: list[float] = Field(default_factory=list)
    spectral_centroid_mean_hz: float = 0.0
    spectral_centroid_std_hz: float = 0.0
    spectral_centroid_timeline_hz: list[float] = Field(default_factory=list)
    spectral_bandwidth_mean_hz: float = 0.0
    spectral_bandwidth_std_hz: float = 0.0
    spectral_rolloff_mean_hz: float = 0.0
    spectral_rolloff_std_hz: float = 0.0
    zcr_mean: float = 0.0
    zcr_std: float = 0.0
    zcr_timeline: list[float] = Field(default_factory=list)
    mfcc_mean: list[float] = Field(default_factory=list)
    mfcc_std: list[float] = Field(default_factory=list)
    mfcc_matrix: list[list[float]] = Field(default_factory=list)
    mfcc_times_sec: list[float] = Field(default_factory=list)
    chroma_labels: list[str] = Field(
        default_factory=lambda: [
            "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
        ]
    )
    chroma_mean: list[float] = Field(default_factory=list)
    chroma_matrix: list[list[float]] = Field(default_factory=list)
    chroma_times_sec: list[float] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RhythmAnalysisResult(BaseModel):
    status: ModuleStatus = ModuleStatus.COMPLETED
    bpm: Optional[float] = None
    is_ambiguous: bool = False
    stability_label: str = "unknown"
    tempo_candidates: list[dict[str, float]] = Field(default_factory=list)
    beat_times_sec: list[float] = Field(default_factory=list)
    beat_count: int = 0
    onset_times_sec: list[float] = Field(default_factory=list)
    onset_envelope_times_sec: list[float] = Field(default_factory=list)
    onset_strength_envelope: list[float] = Field(default_factory=list)
    onset_strength_mean: float = 0.0
    limitations: list[str] = Field(default_factory=list)


class PitchAnalysisResult(BaseModel):
    status: ModuleStatus = ModuleStatus.COMPLETED
    f0_method: str = "librosa.pyin"
    f0_times_sec: list[float] = Field(default_factory=list)
    f0_hz: list[Optional[float]] = Field(default_factory=list)
    voiced_probabilities: list[float] = Field(default_factory=list)
    voiced_ratio: float = 0.0
    f0_min_hz: Optional[float] = None
    f0_median_hz: Optional[float] = None
    f0_max_hz: Optional[float] = None
    pitch_range_semitones: Optional[float] = None
    estimated_key: str = "Unable to determine"
    key_mode: str = "unknown"
    key_correlation_score: Optional[float] = None
    key_ambiguity: bool = True
    key_candidates: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class SilentSegment(BaseModel):
    start_sec: float
    end_sec: float
    duration_sec: float


class QualityAnalysisResult(BaseModel):
    status: ModuleStatus = ModuleStatus.COMPLETED
    peak_amplitude: float = 0.0
    peak_dbfs: float = -120.0
    rms_dbfs: float = -120.0
    crest_factor_db: float = 0.0
    dynamic_range_db: float = 0.0
    lufs_integrated: Optional[float] = None
    lufs_supported: bool = False
    lufs_standard: str = "ITU-R BS.1770-4 (pyloudnorm)"
    clipping_detected: bool = False
    clipped_sample_count: int = 0
    clipped_percentage: float = 0.0
    clipping_threshold: float = 0.99
    silence_detected: bool = False
    silence_ratio: float = 0.0
    silent_segments: list[SilentSegment] = Field(default_factory=list)
    is_stereo: bool = False
    left_rms_dbfs: Optional[float] = None
    right_rms_dbfs: Optional[float] = None
    channel_balance_db: Optional[float] = None
    channel_balance_label: str = "Mono signal"
    band_energy_pct: dict[str, float] = Field(default_factory=dict)
    band_energy_db: dict[str, float] = Field(default_factory=dict)
    technical_quality_index: float = 0.0
    technical_quality_explanation: str = ""
    score_formula_description: str = ""
    limitations: list[str] = Field(default_factory=list)


# --- Phase 3 Structured Schemas ---

class SegmentPrediction(BaseModel):
    start_sec: float
    end_sec: float
    top_label: str
    labels: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    note: str = ""


class MoodAnalysisResult(BaseModel):
    status: ModuleStatus = ModuleStatus.COMPLETED
    display_status: str = "Completed"
    model_name: str = ""
    model_version: str = ""
    score_type: str = "uncalibrated_model_score"
    score_meaning: str = ""
    supported_labels: list[str] = Field(default_factory=list)
    unsupported_labels: list[str] = Field(default_factory=list)
    top_moods: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    raw_model_scores: dict[str, float] = Field(default_factory=dict)
    inferred_associations: list[dict[str, str]] = Field(default_factory=list)
    segments: list[SegmentPrediction] = Field(default_factory=list)
    supporting_acoustic_features: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None
    inference_time_sec: float = 0.0


class GenreAnalysisResult(BaseModel):
    status: ModuleStatus = ModuleStatus.COMPLETED
    display_status: str = "Completed"
    model_name: str = ""
    model_version: str = ""
    score_type: str = "uncalibrated_audioset_sigmoid"
    score_meaning: str = ""
    supported_labels: list[str] = Field(default_factory=list)
    unsupported_labels: list[str] = Field(default_factory=list)
    predicted_genres: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    raw_audioset_music_tags: dict[str, float] = Field(default_factory=dict)
    segments: list[SegmentPrediction] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None
    inference_time_sec: float = 0.0


class InstrumentDetectionItem(BaseModel):
    label: str
    family: str
    score: float
    is_indian_instrument: bool = False
    support_tier: str = "direct_ontology_match"


class InstrumentAnalysisResult(BaseModel):
    status: ModuleStatus = ModuleStatus.COMPLETED
    display_status: str = "Completed"
    model_name: str = ""
    model_version: str = ""
    score_type: str = "uncalibrated_audioset_sigmoid"
    score_meaning: str = ""
    supported_labels: list[str] = Field(default_factory=list)
    unsupported_labels: list[str] = Field(default_factory=list)
    predicted_instruments: list[InstrumentDetectionItem] = Field(default_factory=list)
    instrument_families: dict[str, float] = Field(default_factory=dict)
    scores: dict[str, float] = Field(default_factory=dict)
    segments: list[SegmentPrediction] = Field(default_factory=list)
    activity_timeline: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None
    inference_time_sec: float = 0.0


class RecommendationItem(BaseModel):
    context: str
    suitability_score: float
    score_type: str = "heuristic_suitability_score"
    rationale: str
    supporting_signals: list[str] = Field(default_factory=list)


class RecommendationResult(BaseModel):
    status: ModuleStatus = ModuleStatus.COMPLETED
    display_status: str = "Completed"
    methodology: str = "Rule-based & feature-fusion heuristic (non-probabilistic)"
    score_type: str = "heuristic_suitability_score"
    disclaimer: str = (
        "Suitability scores are deterministic heuristics combining acoustic features and available AI tags. "
        "They are not calibrated probabilities and do not guarantee emotional, psychological, or medical effects."
    )
    recommendations: list[RecommendationItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None


class EmbeddingBundle(BaseModel):
    status: ModuleStatus = ModuleStatus.COMPLETED
    method: str = "acoustic_feature_baseline"
    model_name: str = "Librosa/DSP Acoustic Vector"
    neural_embedding_dim: int = 0
    neural_embedding: list[float] = Field(default_factory=list)
    acoustic_baseline_dim: int = 0
    acoustic_baseline_vector: list[float] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


# --- Phase 4 Structured Schemas ---

class StemInfo(BaseModel):
    """Metadata and waveform preview for a separated stem (never exposes local OS paths)."""

    stem_name: str
    stored_filename: str
    sample_rate: int
    channels: int
    duration_sec: float
    rms_dbfs: float
    peak_dbfs: float
    waveform_times_sec: list[float] = Field(default_factory=list)
    waveform_amplitude: list[float] = Field(default_factory=list)


class SourceSeparationResult(BaseModel):
    status: ModuleStatus = ModuleStatus.DISABLED
    display_status: str = "Disabled in active profile"
    model_name: str = "torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS"
    model_version: str = "HDemucs (torchaudio)"
    model_license: str = "BSD-2-Clause (torchaudio code); Meta Hybrid Demucs weights"
    sample_rate: int = 44100
    duration_sec: float = 0.0
    chunk_sec: float = 10.0
    overlap_sec: float = 1.0
    device_used: str = "cpu"
    stems: dict[str, StemInfo] = Field(default_factory=dict)
    artifact_warning: str = (
        "Separated stems are neural estimates and are not a perfect reconstruction; "
        "they may contain bleed, phase artifacts, or suppressed harmonics."
    )
    load_time_sec: float = 0.0
    inference_time_sec: float = 0.0
    peak_rss_mb: Optional[float] = None
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None


class VocalSegmentAnalysis(BaseModel):
    start_sec: float
    end_sec: float
    duration_sec: float
    status: ModuleStatus = ModuleStatus.COMPLETED
    vocal_activity_ratio: float = 0.0
    rms_dbfs: float = -120.0
    median_f0_hz: Optional[float] = None
    f0_min_hz: Optional[float] = None
    f0_max_hz: Optional[float] = None
    pitch_stability_cents_std: Optional[float] = None
    vibrato_rate_hz: Optional[float] = None
    vibrato_extent_cents: Optional[float] = None
    pitch_correction_indicator_score: Optional[float] = None
    signal_quality_note: str = ""
    unable_to_determine_reason: Optional[str] = None


class VocalIntelligenceResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Unable to determine"
    input_source: str = "unavailable"  # isolated_vocal_stem | full_mix_fallback | unavailable
    pitch_method: str = "librosa.pyin"
    vocal_activity_ratio: float = 0.0
    voiced_duration_sec: float = 0.0
    unvoiced_duration_sec: float = 0.0
    silence_breath_ratio: float = 0.0
    f0_times_sec: list[float] = Field(default_factory=list)
    f0_hz: list[Optional[float]] = Field(default_factory=list)
    voiced_probabilities: list[float] = Field(default_factory=list)
    vocal_rms_times_sec: list[float] = Field(default_factory=list)
    vocal_rms_db: list[float] = Field(default_factory=list)
    f0_median_hz: Optional[float] = None
    f0_p10_hz: Optional[float] = None
    f0_p90_hz: Optional[float] = None
    f0_min_robust_hz: Optional[float] = None
    f0_max_robust_hz: Optional[float] = None
    vocal_range_semitones: Optional[float] = None
    vocal_range_octaves: Optional[float] = None
    estimated_note_range: str = "Unable to determine"
    pitch_stability_cents_std: Optional[float] = None
    pitch_transition_rate_hz: Optional[float] = None
    vocal_rms_dbfs: float = -120.0
    vocal_lufs_integrated: Optional[float] = None
    vibrato_rate_hz: Optional[float] = None
    vibrato_extent_cents: Optional[float] = None
    vocal_to_accompaniment_db: Optional[float] = None
    vocal_clarity_index: Optional[float] = None
    backing_vocal_harmony_status: str = (
        "Not independently separated: HDemucs outputs a single combined vocals stem; "
        "lead vs. backing vocals cannot be separated or attributed."
    )
    segments: list[VocalSegmentAnalysis] = Field(default_factory=list)
    measured_features_summary: dict[str, Any] = Field(default_factory=dict)
    experimental_interpretations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None
    inference_time_sec: float = 0.0


class AutoTuneEvidenceResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Unable to determine"
    method_version: str = "experimental-pitch-evidence-v0.4"
    evidence_category: str = "Unable to determine"
    experimental_heuristic_score: Optional[float] = None
    score_type: str = "uncalibrated_experimental_heuristic_score"
    supporting_measurements: dict[str, Any] = Field(default_factory=dict)
    segments: list[dict[str, Any]] = Field(default_factory=list)
    data_quality_indicators: dict[str, Any] = Field(default_factory=dict)
    alternative_explanations: list[str] = Field(default_factory=list)
    reasons_for_uncertainty: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None


class FutureModuleResult(BaseModel):
    """Standardized output contract for planned AI modules (Phase 6–8)."""

    module_name: str
    status: ModuleStatus = ModuleStatus.NOT_CONFIGURED
    display_status: str = "Model not configured"
    model_name: str = "Not configured"
    model_version: str = "N/A"
    prediction_labels: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    score_type: str = "not_applicable"
    supporting_evidence: list[str] = Field(default_factory=list)
    segments: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None


# --- Phase 5 Structured Schemas (Raag Intelligence) ---

class TonicCandidate(BaseModel):
    tonic_hz: float
    note_name: str
    salience_score: float
    drone_evidence_score: float = 0.0
    pitch_histogram_support: float = 0.0


class TonicEstimationResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Unable to determine"
    method: str = "harmonic_salience_drone_histogram"
    manual_override_used: bool = False
    estimated_tonic_hz: Optional[float] = None
    note_name: str = "Unable to determine"
    reliability_score: float = 0.0
    reliability_label: str = "unavailable"
    candidates: list[TonicCandidate] = Field(default_factory=list)
    supporting_measurements: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None


class MelodyExtractionResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Unable to determine"
    source_used: str = "unavailable"
    method: str = "librosa.pyin_hpss_filtered"
    duration_sec: float = 0.0
    voiced_ratio: float = 0.0
    voiced_duration_sec: float = 0.0
    mean_voicing_prob: float = 0.0
    quality_label: str = "unavailable"
    times_sec: list[float] = Field(default_factory=list)
    f0_hz: list[Optional[float]] = Field(default_factory=list)
    voiced_probabilities: list[float] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None


class SwaraAnalysisResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Unable to determine"
    tonic_hz: Optional[float] = None
    relative_cents_times_sec: list[float] = Field(default_factory=list)
    relative_cents: list[Optional[float]] = Field(default_factory=list)
    swara_labels_timeline: list[Optional[str]] = Field(default_factory=list)
    swara_occupancy_pct: dict[str, float] = Field(default_factory=dict)
    swara_mean_duration_sec: dict[str, float] = Field(default_factory=dict)
    cent_histogram_bins: list[float] = Field(default_factory=list)
    cent_histogram_weights: list[float] = Field(default_factory=list)
    ascending_transitions: int = 0
    descending_transitions: int = 0
    interval_distribution: dict[str, int] = Field(default_factory=dict)
    sustained_swara_patterns: list[dict[str, Any]] = Field(default_factory=list)
    ornamentation_indicators: dict[str, Any] = Field(default_factory=dict)
    transition_matrix_labels: list[str] = Field(default_factory=list)
    transition_matrix: list[list[float]] = Field(default_factory=list)
    detected_swara_sequence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None


class PakadMatchItem(BaseModel):
    raag_id: str
    raag_name: str
    tradition: str
    matched_phrase_text: str
    phrase_type: str
    start_sec: float
    end_sec: float
    match_score: float
    score_type: str = "uncalibrated_dtw_phrase_similarity"
    supporting_evidence: str = ""
    limitations: list[str] = Field(default_factory=list)


class RaagCandidateItem(BaseModel):
    raag_id: str
    name_en: str
    name_hi: str = ""
    name_gu: str = ""
    tradition: str
    classification: str = ""
    score: float
    score_type: str = "uncalibrated_reference_matching_score"
    swara_alignment_score: float = 0.0
    transition_alignment_score: float = 0.0
    phrase_match_score: float = 0.0
    supporting_evidence: list[str] = Field(default_factory=list)
    distinguishing_notes: str = ""
    traditional_context: str = ""


class RaagSegmentResult(BaseModel):
    start_sec: float
    end_sec: float
    duration_sec: float
    status: str
    primary_candidate: str = "Unknown / No reliable match"
    primary_raag_id: Optional[str] = None
    tradition: str = "Unknown"
    alternative_candidates: list[str] = Field(default_factory=list)
    score: Optional[float] = None
    supporting_evidence: str = ""
    uncertainty_note: str = ""


class RaagTransitionMarker(BaseModel):
    timestamp_sec: float
    from_raag: str
    to_raag: str
    score_delta: float
    note: str = "Experimental transition marker; requires sustained melodic evidence and multi-Raag validation."


class RaagIntelligenceResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Unable to determine"
    recognition_outcome: str = "unable_to_determine"
    method: str = "reference_based_experimental"
    supervised_classifier_status: str = "not_trained_labelled_dataset_required"
    model_name: str = "Reference-Based Tonic-Relative DTW & Transition Matcher (Experimental)"
    model_version: str = "0.5.0-experimental"
    score_type: str = "uncalibrated_reference_matching_score"
    tradition_filter: str = "auto"
    primary_candidate: Optional[RaagCandidateItem] = None
    alternative_candidates: list[RaagCandidateItem] = Field(default_factory=list)
    tonic: TonicEstimationResult = Field(default_factory=TonicEstimationResult)
    melody: MelodyExtractionResult = Field(default_factory=MelodyExtractionResult)
    swara: SwaraAnalysisResult = Field(default_factory=SwaraAnalysisResult)
    pakad_matches: list[PakadMatchItem] = Field(default_factory=list)
    segments: list[RaagSegmentResult] = Field(default_factory=list)
    transitions: list[RaagTransitionMarker] = Field(default_factory=list)
    wellness_reference_ids: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None
    inference_time_sec: float = 0.0


# --- Phase 6 Structured Schemas (Lyrics, Language, Translation, Lyrical Sentiment & Themes) ---

class WordTimestampItem(BaseModel):
    word: str
    start_sec: float
    end_sec: float


class TranscriptSegment(BaseModel):
    segment_id: int
    start_sec: float
    end_sec: float
    text: str
    language: str = "unknown"
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    compression_ratio: Optional[float] = None
    hallucination_flag: bool = False
    hallucination_reason: Optional[str] = None
    is_uncertain: bool = False
    is_user_edited: bool = False
    is_repeated_chorus: bool = False
    words: list[WordTimestampItem] = Field(default_factory=list)


class LyricsTranscriptionResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Not run / Disabled"
    model_name: str = "faster-whisper (CTranslate2 int8)"
    model_version: str = "small"
    source_used: str = "unavailable"
    requested_language: str = "auto"
    detected_language: Optional[str] = None
    language_probability: Optional[float] = None
    machine_segments: list[TranscriptSegment] = Field(default_factory=list)
    active_segments: list[TranscriptSegment] = Field(default_factory=list)
    machine_full_text: str = ""
    active_full_text: str = ""
    has_user_edits: bool = False
    last_edited_at: Optional[str] = None
    rejected_hallucination_count: int = 0
    quality_indicators: dict[str, Any] = Field(default_factory=dict)
    stale_downstream: bool = False
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None
    inference_time_sec: float = 0.0


class LanguageSegmentItem(BaseModel):
    segment_id: int
    start_sec: float
    end_sec: float
    language: str
    language_name: str
    script_observed: str = "Unknown"
    evidence_source: str = "acoustic_and_lexical"
    is_mixed_candidate: bool = False
    note: str = ""


class LanguageDetectionResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Not run / Disabled"
    method: str = "whisper_audio_lid+langid+lexical_fusion"
    model_name: str = "Whisper Acoustic LID + langid + Lexical Indicators"
    model_version: str = "phase6-v1"
    primary_language: Optional[str] = None
    primary_language_name: str = "Unable to determine"
    secondary_languages: list[str] = Field(default_factory=list)
    mixed_language_detected: bool = False
    code_switching_candidates: list[dict[str, Any]] = Field(default_factory=list)
    language_distribution_pct: dict[str, float] = Field(default_factory=dict)
    segments: list[LanguageSegmentItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None


class TranslatedSegmentItem(BaseModel):
    segment_id: int
    start_sec: float
    end_sec: float
    source_language: str
    target_language: str
    source_text: str
    translated_text: str
    used_pivot: bool = False


class LyricsTranslationResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Not run"
    model_name: str = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
    model_version: str = "ct2-int8"
    source_language: str = "auto"
    target_language: str = "en"
    used_pivot: bool = False
    is_stale: bool = False
    translated_full_text: str = ""
    segments: list[TranslatedSegmentItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None
    inference_time_sec: float = 0.0


class SegmentSentimentItem(BaseModel):
    segment_id: int
    start_sec: float
    end_sec: float
    text_preview: str
    language: str
    label: str
    scores: dict[str, float] = Field(default_factory=dict)
    used_translation_fallback: bool = False


class LyricalSentimentResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Not run"
    model_name: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
    model_version: str = "xlm-r-multilingual"
    score_type: str = "softmax_class_scores_3_polarity"
    overall_label: str = "Unable to determine"
    polarity_scores: dict[str, float] = Field(default_factory=dict)
    segments: list[SegmentSentimentItem] = Field(default_factory=list)
    is_stale: bool = False
    used_translation_fallback: bool = False
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None
    inference_time_sec: float = 0.0


class LyricalThemeItem(BaseModel):
    theme: str
    heuristic_score: float
    matched_keywords: list[str] = Field(default_factory=list)
    segment_ids: list[int] = Field(default_factory=list)
    evidence_excerpts: list[str] = Field(default_factory=list)


class LyricalThemeResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Not run"
    method: str = "multilingual_lexicon_heuristic_v1"
    score_type: str = "uncalibrated_heuristic_keyword_match_score"
    themes: list[LyricalThemeItem] = Field(default_factory=list)
    is_stale: bool = False
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None


# --- Phase 7 Structured Schemas (Music & Wellness Research Intelligence) ---

class UserListeningPreferences(BaseModel):
    preferred_context: str = "Relaxation"
    preferred_language: str = "any"
    vocal_instrumental_pref: str = "any"  # any | instrumental | vocal
    preferred_energy: str = "any"  # any | low | moderate | high
    tempo_min_bpm: Optional[float] = None
    tempo_max_bpm: Optional[float] = None
    preferred_tradition: str = "any"  # any | Hindustani | Carnatic
    preferred_genre: str = "any"
    use_lyrics_influence: bool = True


class WellnessEvidenceItem(BaseModel):
    research_id: str
    title: str
    authors: str
    publication_year: Optional[int] = None
    journal: str = ""
    doi: Optional[str] = None
    source_url: str = ""
    study_design: str = ""
    sample_size: Optional[int] = None
    population: str = ""
    reported_findings: str = ""
    limitations: str = ""
    base_study_level: str
    effective_evidence_level: str
    level_rationale: str = ""
    applicable_contexts: list[str] = Field(default_factory=list)


class WellnessRaagAssociation(BaseModel):
    raag_id: str
    raag_name: str
    tradition: str
    is_conditional: bool = True
    candidate_score: Optional[float] = None
    tonic_reliability: Optional[float] = None
    traditional_context: str = ""
    evidence_level: str = "Level D — Insufficient evidence"
    status_label: str = "Insufficient verified research evidence"
    research_ids: list[str] = Field(default_factory=list)
    findings_summary: str = ""
    limitations: list[str] = Field(default_factory=list)
    uncertainty_note: str = ""


class WellnessContextItem(BaseModel):
    context: str
    suitability_score: float
    score_type: str = "uncalibrated_heuristic_listening_context_suitability_score"
    rationale: str
    supporting_signals: list[str] = Field(default_factory=list)
    research_reference_ids: list[str] = Field(default_factory=list)


class LibraryTrackRecommendation(BaseModel):
    song_id: str
    title: str
    target_context: str
    suitability_score: float
    score_type: str = "uncalibrated_heuristic_listening_context_suitability_score"
    preference_match_notes: list[str] = Field(default_factory=list)
    explanation: str = ""
    raag_note: str = ""
    research_reference_ids: list[str] = Field(default_factory=list)


class WellnessIntelligenceResult(BaseModel):
    status: ModuleStatus = ModuleStatus.UNABLE_TO_DETERMINE
    display_status: str = "Not run"
    method_version: str = "phase7-research-evidence-v1"
    disclaimer: str = (
        "This platform provides educational music analysis and research-informed listening suggestions. "
        "It does not provide medical diagnosis, treatment or guaranteed health benefits."
    )
    measured_musical_characteristics: dict[str, Any] = Field(default_factory=dict)
    listening_contexts: list[WellnessContextItem] = Field(default_factory=list)
    research_associations: list[WellnessEvidenceItem] = Field(default_factory=list)
    raag_associations: list[WellnessRaagAssociation] = Field(default_factory=list)
    evidence_categories_present: list[str] = Field(default_factory=list)
    research_reference_ids: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unable_to_determine_reason: Optional[str] = None
    inference_time_sec: float = 0.0


class AnalysisReport(BaseModel):
    job_id: str
    created_at: str
    pipeline_version: str
    execution_profile: str = "cloud_lightweight"
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    model_telemetry: dict[str, Any] = Field(default_factory=dict)
    metadata: AudioMetadata
    signal: SignalAnalysisResult
    rhythm: RhythmAnalysisResult
    pitch: PitchAnalysisResult
    quality: QualityAnalysisResult
    mood: MoodAnalysisResult
    genre: GenreAnalysisResult
    instruments: InstrumentAnalysisResult
    recommendations: RecommendationResult
    embeddings: EmbeddingBundle
    source_separation: SourceSeparationResult = Field(default_factory=SourceSeparationResult)
    vocal_intelligence: VocalIntelligenceResult = Field(default_factory=VocalIntelligenceResult)
    autotune: AutoTuneEvidenceResult = Field(default_factory=AutoTuneEvidenceResult)
    raag_intelligence: RaagIntelligenceResult = Field(default_factory=RaagIntelligenceResult)
    lyrics_transcription: LyricsTranscriptionResult = Field(default_factory=LyricsTranscriptionResult)
    language_detection: LanguageDetectionResult = Field(default_factory=LanguageDetectionResult)
    lyrics_translation: LyricsTranslationResult = Field(default_factory=LyricsTranslationResult)
    lyrical_sentiment: LyricalSentimentResult = Field(default_factory=LyricalSentimentResult)
    lyrical_themes: LyricalThemeResult = Field(default_factory=LyricalThemeResult)
    wellness_intelligence: WellnessIntelligenceResult = Field(default_factory=WellnessIntelligenceResult)
    future_modules: dict[str, FutureModuleResult] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
