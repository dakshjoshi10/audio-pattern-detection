# Audio Pattern Detection — AI Music Intelligence & Wellness Platform

An educational and research-oriented Python platform for audio signal processing, technical audio quality analysis, general music AI, neural source separation, vocal intelligence, and experimental Indian classical Raag intelligence.

> **Important Product Boundary:** Audio Pattern Detection is an audio-analysis and educational research tool. It is **not** a medical device and never diagnoses, prevents, treats, or cures disease. It does **not** claim definitive forensic attribution of recording plugins or software (such as Auto-Tune), and audio similarity never implies common authorship or copyright infringement.

## Current Implementation Status: Phases 1–10 (Standalone Cloud Ready + Full Local Stack)

### Phase 1 & 2 — Foundation, DSP & Audio Quality (Completed)
- **Secure Audio Upload & Playback:** MP3, WAV, FLAC, M4A decoding (`SoundFile` + `FFmpeg`), magic-byte content validation, configurable limits (`20 MB` max size, `180s` max duration), SHA-256 hashing, isolated per-session storage, and deletion controls.
- **Signal, Rhythm, Pitch & Quality:** Waveform, STFT spectrogram, Welch/FFT spectrum, 13 MFCCs, 12-bin Chroma, RMS, spectral centroid/bandwidth/rolloff, ZCR, BPM + ambiguity, beats/onsets, pYIN F0, Krumhansl-Schmuckler key estimation, clipping/silence detection, dynamic range, ITU-R BS.1770-4 LUFS (`pyloudnorm`), stereo balance, bass/midrange/treble distribution, and JSON/CSV export.

### Phase 3 — General Music AI (Completed + Audited)
- **Pretrained Models:** `MIT/ast-finetuned-audioset-10-10-0.4593` (Cloud & Local) and optional `laion/clap-htsat-unfused` (Advanced Local) for multi-label Genre, Instrument & Family detection, Mood classification (preserving raw AudioSet labels and distinguishing approximate inferred associations), 12-context Heuristic Recommendations, and Space-Guarded Cosine Similarity.

### Phase 4 — Vocal Intelligence & Source Separation (Completed + Audited)
- **Neural 4-Stem Source Separation (`engines/source_separation.py`):** Official `torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS` (`319.19 MiB`) separating `vocals`, `drums`, `bass`, `other`, and combined `instrumental` stems at `44.1 kHz` with chunked overlap-add, proportional peak scaling, per-stem playback, waveforms, WAV downloads, and explicit artifact warnings.
- **Vocal Activity & Pitch Intelligence (`engines/vocal_analysis.py`):** Extracts isolated vocal `F0` contour, median/robust pitch range in semitones/octaves/notes, voiced/unvoiced duration, silence/breath-like ratio, vocal RMS/LUFS, vocal-to-accompaniment ratio (`dB`), periodic vibrato rate/extent (`3.5–8.5 Hz`), and 5s segment-level analysis.
- **Experimental Pitch-Correction Evidence (`engines/autotune_analysis.py`):** Multi-indicator evidence estimator gated against unseparated mixes and low-voicing segments, restricting claims to qualified categories (`Possible evidence of pitch correction`, `No strong evidence detected`, `Unable to determine`) with `Strong evidence` gated off pending labelled evaluation.

### Phase 5 — Raag & Indian Classical Music Intelligence (Reference Engine Completed + Audited; Supervised Training Pending Labelled Corpus)
- **Curated Reference Catalogue (`data/raag_references/raag_catalog.json`):** 40-entry knowledge base (**20 Hindustani**, **20 Carnatic**) with English/Hindi/Gujarati names, strict tradition separation, relative Swaras, Aroha/Avaroha, phrases/Pakads, and reference sources.
- **Tonic (Sa), Predominant Melody & Swara Engines:** Multi-cue CQT harmonic salience + drone constancy + F0 tonic estimator with manual Sa override; HPSS + foreground spectral drone-subtraction `pYIN` melody extractor supporting vocal & instrumental tracks; continuous `1200 * log2(f0/Sa)` cents analysis, 12-Swara occupancy, 12×12 transitions, ornamentation indicators (`meend`, `andolan`, `kan`), and a 41-dim tonic-invariant ML feature vector.
- **Reference-Based Candidate Ranking, Pakad DTW & Timeline Segmentation:** Subsequence DTW Pakad/Aroha/Avaroha matching, open-set non-Raag rejection, and sliding-window multiple-Raag timeline segmentation. Supervised classification (`training/`) remains explicitly marked `not_trained_labelled_dataset_required` pending user-supplied annotated audio.

### Phase 6 — Multilingual Lyrics, Language Detection & Translation (Completed)
- **Transcription Studio (`engines/lyrics_extraction.py`):** Local CPU `int8` `faster-whisper` (`small`, `base`, `tiny`, and optional Gujarati-script `ukta-app/whisper-gujarati-ct2`) with pause-segmented mixed-language decoding, isolated vocal stem reuse, silence/instrumental/loop hallucination rejection (preserving genuine chorus repeats), and manual segment editor (preserving original machine transcripts and flagging stale translations/sentiment).
- **Language Detection & Translation (`engines/language_detection.py`, `engines/translation.py`):** Fuses Whisper acoustic LID, `langid`, and lexical function-word checks without script-only assumptions; translates directly across all 6 EN↔HI↔GU pairs via `JustFrederik/nllb-200-distilled-600M-ct2-int8` (zero pivot).
- **Lyrical Sentiment, Themes & Subtitles (`engines/lyrical_sentiment.py`, `engines/lyrical_themes.py`):** `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` (`Positive`, `Negative`, `Neutral`, `Mixed`, `Unable to determine`; Gujarati zero-shot clearly flagged as experimental), 14-theme multilingual heuristic lexicon, side-by-side Acoustic vs. Lyrical interpretation, formula-safe CSV, and UTF-8 `.txt`, `.srt`, `.vtt`, and `.lrc` exports.

### Phase 7 — Music & Wellness Research Intelligence (Completed)
- **Verified Literature Catalog (`data/wellness_research/research_catalog.json`):** 18 PubMed/Crossref-verified peer-reviewed studies (meta-analyses, Cochrane reviews, exercise reviews, neuroimaging reviews, and Hindustani/Carnatic exploratory trials) plus explicit Level C Hindustani Prahar / Carnatic Bhava sources.
- **Claim-Specific Evidence Grading (`engines/evidence_evaluation.py`):** 4 project-internal evidence levels (`Level A` clinical research, `Level B` preliminary, `Level C` traditional, `Level D` insufficient) enforcing claim-specific downgrades (therapist-delivered music therapy `R02` -> `Level D` for passive listening; null/very-low GRADE reviews `R03`/`R08`/`R15` -> `Level D`; context mismatches -> `Level D`).
- **Raag Research & Uncertainty (`engines/wellness_engine.py`):** Distinguishes Hindustani vs. Carnatic entries, marks unstudied Raags (`37/40`) explicitly as `"Insufficient verified research evidence"`, attaches conditional links only for studied Raags (`h_bhairavi`, `h_malkauns`, `h_todi`), and suppresses links when tonic reliability `< 0.35`.
- **Listening-Context Suitability & Private Library Ranking:** Explainable, uncalibrated 12-context suitability heuristics + private session library recommendations and temporary collections in [pages/wellness_research.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/pages/wellness_research.py), backed by JSON/CSV wellness exports.

### Phase 8 — Full-Platform Backend, PostgreSQL, Auth, Celery Workers & Advanced Reports (Completed)
- **Dual Execution Modes (`APP_MODE`):** `standalone` (zero DB/Redis demonstration mode) vs. fail-closed `full_platform` (Flask REST API `/api/v1/*` + PostgreSQL + Redis + Celery + Private Storage).
- **Database & Migrations (`database/`):** 23 normalized PostgreSQL tables via SQLAlchemy 2.0 + Alembic (`0001_phase8_initial`), idempotent RBAC seeding, zero raw binary audio in PostgreSQL, and transcription revision history.
- **Auth, RBAC & Private Storage:** Argon2id password hashing, short-lived JWT access tokens + rotating SHA-256 refresh families, Redis sliding-window login rate limiting, per-user SHA-256 duplicate checks & storage quotas, cross-user IDOR isolation, and non-sensitive Admin Monitor.
- **Background & Batch Processing (`backend/`):** Redis + Celery (`concurrency=1`) with child-process heavy AI isolation (`WORKER_ISOLATE_HEAVY_MODELS`), cooperative cancellation, retries, and multi-track batches.
- **Indic-Shaped PDF & Excel Reports (`reports/pdf_exporter.py`, `reports/excel_exporter.py`):** WeasyPrint 70.0 (Pango + HarfBuzz Devanagari & Gujarati shaping, embedded waveform/spectrogram charts, `@page` numbers, disclaimer) and macro-free formula-safe OpenPyXL workbooks (+ batch workbooks).
- **Docker Orchestration:** Development `docker-compose.yml` and non-root `docker/Dockerfile.{backend,frontend}`.

### Planned Modules (Phase 9, Marked `Model not configured` / `Not yet available`)
- Supervised Raag Classifier Training (`Phase 9`, planned in [docs/RAAG_TRAINING_PLAN.md](docs/RAAG_TRAINING_PLAN.md) pending explicit user approval for >2 GB `Zenodo 7278505`).

## Quick Start (Standalone Streamlit Mode — Recommended)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
APP_MODE=standalone EXECUTION_PROFILE=cloud_lightweight streamlit run app.py --server.port 8501 --server.address localhost
```

Open `http://localhost:8501` in your browser. Zero PostgreSQL, Redis, Docker, or external APIs required.

### Full Local AI & Optional Backend
To enable all local pretrained neural models (AST, CLAP, Hybrid Demucs, Faster-Whisper, NLLB-200, XLM-RoBERTa) and optional PostgreSQL/Redis/Celery platform infrastructure:
```bash
pip install -r requirements-advanced.txt -r requirements-backend.txt
```
See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) and [docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md).

## Streamlit Community Cloud Deployment
- **Execution Mode:** `APP_MODE=standalone` (`cloud_lightweight` profile)
- **Entrypoint:** `app.py` (dependencies from [requirements.txt](requirements.txt) and [packages.txt](packages.txt))
- **Python Version (Manual Selection Required):** Open **Advanced settings** on Streamlit Community Cloud and select **Python `3.11`**. Do **not** rely on `.python-version` or `runtime.txt`; leaving Streamlit Cloud on its default Python `3.14+` causes NumPy/scientific source builds from `.tar.gz` instead of precompiled Linux x86-64 `cp311` wheels.
- **Scientific & Validation Disclosure:** Pretrained neural audio/NLP models are optional and omitted from minimal cloud builds; in lightweight cloud deployments, DSP signal analysis, rhythm/pitch estimation, audio quality metrics, tonic/Swara analysis, 40-Raag DTW reference matching, manual lyrics analysis, wellness evidence research, and PDF/Excel/JSON/CSV exports remain fully active while absent neural modules report `"Model unavailable"`. Supervised Raag classifier training (`training/`) remains marked `Model not configured` pending external annotated datasets (`Zenodo 7278505`).

## Documentation Index
- [Architecture](docs/ARCHITECTURE.md)
- [Model Selection](docs/MODEL_SELECTION.md)
- [Model Cards](docs/MODEL_CARDS.md)
- [Source Separation](docs/SOURCE_SEPARATION.md)
- [Vocal Intelligence](docs/VOCAL_INTELLIGENCE.md)
- [Pitch-Correction Methodology](docs/PITCH_CORRECTION_METHODOLOGY.md)
- [Pitch-Correction Validation Plan](docs/PITCH_CORRECTION_VALIDATION_PLAN.md)
- [Raag Intelligence Architecture](docs/RAAG_INTELLIGENCE.md)
- [Tonic Estimation Methodology](docs/TONIC_ESTIMATION.md)
- [Swara Analysis Methodology](docs/SWARA_ANALYSIS.md)
- [Raag Datasets & Licenses](docs/RAAG_DATASETS.md)
- [Raag Classification & Open-Set Rejection](docs/RAAG_CLASSIFICATION.md)
- [Multiple-Raag Segmentation](docs/MULTIPLE_RAAG_SEGMENTATION.md)
- [Raag Validation Results](docs/RAAG_VALIDATION_RESULTS.md)
- [Lyrics Intelligence Architecture](docs/LYRICS_INTELLIGENCE.md)
- [Language Detection Methodology](docs/LANGUAGE_DETECTION.md)
- [Transcription Model Evaluation](docs/TRANSCRIPTION_MODELS.md)
- [Translation Model Evaluation](docs/TRANSLATION_MODELS.md)
- [Lyrical Sentiment & Themes](docs/LYRICAL_SENTIMENT.md)
- [Lyrics Validation Results](docs/LYRICS_VALIDATION_RESULTS.md)
- [Wellness Intelligence Architecture](docs/WELLNESS_INTELLIGENCE.md)
- [Wellness Research References](docs/WELLNESS_RESEARCH_REFERENCES.md)
- [Evidence Grading Methodology](docs/EVIDENCE_GRADING.md)
- [Listening Recommendations](docs/LISTENING_RECOMMENDATIONS.md)
- [Wellness Limitations](docs/WELLNESS_LIMITATIONS.md)
- [Supervised Raag Training Plan](docs/RAAG_TRAINING_PLAN.md)
- [Backend Architecture](docs/BACKEND_ARCHITECTURE.md)
- [Database Schema](docs/DATABASE_SCHEMA.md)
- [API Reference](docs/API_REFERENCE.md)
- [Authentication & Security](docs/AUTHENTICATION.md)
- [Security Architecture](docs/SECURITY_ARCHITECTURE.md)
- [Background Processing](docs/BACKGROUND_PROCESSING.md)
- [Storage Architecture](docs/STORAGE_ARCHITECTURE.md)
- [Report Generation](docs/REPORT_GENERATION.md)
- [Administration](docs/ADMINISTRATION.md)
- [Local Setup](docs/LOCAL_SETUP.md)
- [Docker Setup](docs/DOCKER_SETUP.md)
- [Performance Benchmarks](docs/PERFORMANCE_BENCHMARKS.md)
- [Implementation Plan](docs/IMPLEMENTATION_PLAN.md)
- [Requirements Traceability](docs/REQUIREMENTS_TRACEABILITY.md)
- [Model Strategy](docs/MODEL_STRATEGY.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Test Results](docs/TEST_RESULTS.md)
- [Licenses](LICENSES.md)
