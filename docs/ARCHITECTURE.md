# System Architecture (Phase 1–8)

Audio Pattern Detection operates in two explicit infrastructure modes (`APP_MODE=standalone` vs. `APP_MODE=full_platform`) sharing a decoupled analysis core so logic is never duplicated across Streamlit, Flask, and Celery workers. See [BACKEND_ARCHITECTURE.md](BACKEND_ARCHITECTURE.md) for full-platform details.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Presentation Layer                              │
│  Streamlit Dashboard (`app.py`, `pages/*.py`, `ui/*.py`, `locales/*.json`)│
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      Application Service Facade                         │
│             `backend/services.py` (AudioIntelligenceService)            │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                  Core Pipeline & Session Isolation                      │
│  `core/config.py` • `core/storage.py` • `core/audio_loader.py`          │
│  `core/preprocessing.py` • `core/schemas.py` • `core/pipeline.py`       │
└───────────┬───────────────────────┬─────────────────────────┬───────────┘
            │                       │                         │
            ▼                       ▼                         ▼
┌───────────────────┐   ┌───────────────────────┐   ┌─────────────────────┐
│ Phase 1-2 DSP     │   │ Phase 3-6 AI & NLP    │   │ Phase 7 Wellness &  │
│ `signal_analysis` │   │ `model_manager`       │   │ Phase 8 Contracts   │
│ `rhythm_analysis` │   │ `mood`, `genre`,      │   │ `evidence_evaluation`│
│ `pitch_analysis`  │   │ `instrument`,         │   │ `wellness_engine`   │
│ `quality_analysis`│   │ `similarity_engine`   │   │ `database/schema.sql`│
└───────────────────┘   │ `recommendation_...`  │
                        │ `source_separation`   │
                        │ `vocal_analysis`      │
                        │ `autotune_analysis`   │
                        │ `tonic_estimation`    │
                        │ `melody_extraction`   │
                        │ `swara_analysis`      │
                        │ `raag_features`       │
                        │ `pakad_matching`      │
                        │ `raag_classifier`     │
                        │ `raag_segmentation`   │
                        │ `raag_detection`      │
                        │ `lyrics_extraction`   │
                        │ `language_detection`  │
                        │ `translation`         │
                        │ `lyrical_sentiment`   │
                        │ `lyrical_themes`      │
                        └───────────────────────┘
```

## Phase 4–7 Architectural Highlights
1. **Coordinated Heavy-Model Cache Eviction:** [engines/model_manager.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/model_manager.py) coordinates cache clearing across Phase 3 (`AST`/`CLAP`), Phase 4 (`HDemucs`), and Phase 6 (`Faster-Whisper`, `CT2 NLLB-200`, `XLM-RoBERTa`) so multiple heavy models never remain resident concurrently.
2. **Stem & Transcript Provenance Reuse:** Phase 5 (`analyze_raag`) and Phase 6 (`extract_lyrics`) automatically reuse existing Phase 4 isolated vocal stems on disk without repeating separation; manual lyrics corrections preserve `machine_segments` read-only and mark translations/sentiment stale.
3. **Orthogonal UI vs. Song vs. Translation Languages:** Interface localization, Whisper transcription language, and NLLB-200 translation target remain strictly independent.
4. **Zero-Download Wellness Intelligence Reuse:** Phase 7 (`analyze_wellness` + `evidence_evaluation` + `recommend_from_library`) fuses already-computed `AnalysisReport` fields with curated local literature metadata without repeating expensive neural passes or downloading weights.
