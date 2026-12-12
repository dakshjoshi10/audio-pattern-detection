"""Model registry metadata covering Phase 1-4 active models and Phase 5-8 planned modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCardEntry:
    module_name: str
    target_phase: str
    status: str
    model_id: str
    license: str
    notes: str


MODEL_REGISTRY_CATALOG: list[ModelCardEntry] = [
    ModelCardEntry("signal_analysis", "Phase 2", "active", "Librosa/SciPy/NumPy DSP", "ISC / BSD-3-Clause", "Deterministic waveform, spectrogram, FFT, MFCC, chroma"),
    ModelCardEntry("rhythm_analysis", "Phase 2", "active", "Librosa Beat/Onset", "ISC", "Tempo, onset strength, beat tracking with ambiguity detection"),
    ModelCardEntry("pitch_analysis", "Phase 2", "active", "Librosa pYIN + Krumhansl", "ISC", "F0 pitch contour & chroma key estimation with ambiguity handling"),
    ModelCardEntry("quality_analysis", "Phase 2", "active", "PyLoudNorm + NumPy/SciPy", "MIT / BSD-3-Clause", "ITU-R BS.1770-4 LUFS, clipping, silence, stereo, band energy"),
    ModelCardEntry("mood_detection", "Phase 3", "active", "MIT/ast-finetuned-audioset-10-10-0.4593 (Cloud) | laion/clap-htsat-unfused (Advanced)", "BSD-3-Clause | Apache-2.0", "Multi-label acoustic mood; preserves raw labels & flags inferred associations"),
    ModelCardEntry("genre_detection", "Phase 3", "active", "MIT/ast-finetuned-audioset-10-10-0.4593", "BSD-3-Clause", "10 AudioSet-supported genres; 9 Indian/subgenre labels explicitly marked unsupported"),
    ModelCardEntry("instrument_detection", "Phase 3", "active", "MIT/ast-finetuned-audioset-10-10-0.4593", "BSD-3-Clause", "Tabla, Sitar, 9 Western instruments, and AudioSet parent instrument families"),
    ModelCardEntry("similarity_engine", "Phase 3", "active", "CLAP 512-d / AST 768-d / 34-d DSP Baseline", "Apache-2.0 / BSD-3-Clause", "Space-guarded cosine similarity; never implies copyright infringement"),
    ModelCardEntry("recommendation_engine", "Phase 3", "active", "Feature-Fusion Heuristic v1", "Project Internal", "12 listening contexts using heuristic suitability scores (0-1)"),
    ModelCardEntry("source_separation", "Phase 4", "active_opt_in", "torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS", "BSD-2-Clause / Meta Hybrid Demucs", "4-stem separation (vocals, drums, bass, other) + instrumental; opt-in in Advanced Profile"),
    ModelCardEntry("vocal_analysis", "Phase 4", "active", "Librosa pYIN + PyLoudNorm + FFT Vibrato", "ISC / MIT", "Vocal activity, F0 contour, range, vibrato, V/A ratio, 5s segments"),
    ModelCardEntry("autotune_analysis", "Phase 4", "experimental", "experimental-pitch-evidence-v0.4", "Project Internal", "Multi-indicator pitch-correction evidence; Strong category gated off pending validation"),
    ModelCardEntry("tonic_estimation", "Phase 5", "active", "Harmonic-Salience + Drone + F0 Histogram", "Project Internal (BSD/ISC deps)", "Gulati/Salamon-inspired Sa estimator with manual override"),
    ModelCardEntry("swara_analysis", "Phase 5", "active", "Sa-Relative Cents + 12-Swara Transition", "Project Internal", "Continuous cent contour + occupancy + transition matrix + ornamentation"),
    ModelCardEntry("raag_detection", "Phase 5", "experimental_reference_based", "DTW Pakad + Aroha/Avaroha + Swara Matcher (40-Raag Catalog)", "Curated References", "Experimental reference matching; supervised classifier pending labelled corpus"),
    ModelCardEntry("language_detection", "Phase 6", "active", "Whisper Acoustic LID + langid + Lexical Indicators", "MIT / BSD-2-Clause", "Segment-level & mixed-language candidates across EN/HI/GU + open ISO set"),
    ModelCardEntry("lyrics_extraction", "Phase 6", "active_opt_in", "Systran/faster-whisper-small & base | ukta-app/whisper-gujarati-ct2 (int8)", "MIT | Apache-2.0", "Timestamped ASR with hallucination rejection, isolated vocal support, and user edit provenance"),
    ModelCardEntry("translation", "Phase 6", "active_opt_in", "JustFrederik/nllb-200-distilled-600M-ct2-int8", "CC-BY-NC-4.0 (Non-Commercial)", "Direct 6-direction EN↔HI↔GU CTranslate2 int8 translation (no English pivot)"),
    ModelCardEntry("lyrical_sentiment", "Phase 6", "active_opt_in", "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual", "Check Upstream HF Repo", "Multilingual 3-polarity + Mixed lyrical sentiment; isolated from acoustic mood"),
    ModelCardEntry("lyrical_themes", "Phase 6", "active", "multilingual_lexicon_heuristic_v1", "Project Internal", "14-theme EN/HI/GU heuristic keyword matcher linked directly to lyric segments"),
    ModelCardEntry("evidence_evaluation", "Phase 7", "active", "Internal Level A–D Claim-Specific Appraisal", "Project Internal", "Evaluates study design, N, bias/GRADE, and intervention mismatch (clinical vs passive listening)"),
    ModelCardEntry("wellness_engine", "Phase 7", "active", "Verified 18-Study Knowledge Base + Heuristic Context Matcher", "Curated Peer-Reviewed Citations", "Non-medical educational research links, Level C Prahar context separation, library ranking"),
    ModelCardEntry("pdf_xlsx_reports", "Phase 8", "active", "WeasyPrint 70.0 (HarfBuzz/Pango) + OpenPyXL 3.1.5", "BSD-3-Clause | MIT", "Indic-shaped EN/HI/GU PDF reports & macro-free formula-safe Excel workbooks"),
    ModelCardEntry("flask_postgres_workers", "Phase 8", "active", "Flask 3.1 + SQLAlchemy 2.0/Alembic + PostgreSQL + Redis + Celery 5.7", "BSD-3-Clause | MIT | PostgreSQL", "Full-platform REST API, Argon2id/JWT auth, RBAC, and isolated background jobs"),
    ModelCardEntry("raag_supervised_ml", "Phase 9", "not_configured", "Not trained (Zenodo 7278505 planned)", "CC-BY-4.0 (Planned)", "Requires explicit approval to download 3.36 GiB CompMusic contour dataset"),
]
