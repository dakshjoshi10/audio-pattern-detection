# Listening-Context Recommendation & Private Library Ranking Methodology

Implemented in [engines/recommendation_engine.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/recommendation_engine.py) (`generate_wellness_context_suitability`) and [engines/wellness_engine.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/wellness_engine.py) (`recommend_from_library`).

## 1. Supported Phase 7 Listening Contexts
`Relaxation`, `Meditation`, `Study`, `Concentration`, `Work`, `Sleep preparation`, `Exercise`, `Motivation`, `Yoga`, `Leisure`, `Devotional listening`, and `Personal reflection`.

## 2. Explainable Feature Fusion (Non-Probabilistic)
Each context computes a bounded `[0.05, 0.99]` score explicitly labelled:
`score_type = "uncalibrated_heuristic_listening_context_suitability_score"`

Feature inputs are taken strictly from computed fields:
- **DSP Measurements:** Tempo (`bpm`), `rms_mean`, `lufs_integrated`, `dynamic_range_db`, `spectral_centroid_mean_hz`, `rhythm.stability_label`, and `quality.clipping_detected` (excessive distortion/harsh loudness penalizes calm/sleep/meditation heuristics).
- **Optional Phase 3–6 Signals (never faked when missing):**
  - Acoustic Mood (`MoodAnalysisResult`), Genre (`GenreAnalysisResult`), Instruments (`InstrumentAnalysisResult`).
  - Vocal Presence Ratio (`vocal_activity_ratio`): helps prioritize low-vocal/instrumental tracks for `Study` / `Concentration` heuristics (informed by `R15`–`R17` showing lyrics can distract verbal reading, though preferences vary).
  - Conditional Raag matches & Lyrical Sentiment/Themes (when `preferences.use_lyrics_influence=True`).

## 3. Optional User Preferences & Privacy Guardrails
Users may optionally specify within the Streamlit session (`st.session_state`):
- Preferred context, musical language, vocal vs. instrumental preference, energy level (`low`/`moderate`/`high`), target BPM window, musical tradition (`Hindustani`/`Carnatic`), genre, and lyrics toggle.
- **Zero Medical/Personal Data Collection:** The platform never collects medical history, psychiatric diagnoses, or biometrics.
- **Private Library Only:** `recommend_from_library(...)` ranks strictly the user's already-uploaded session recordings and builds temporary session collections (e.g., Relaxation, Study, Meditation, Exercise, Sleep preparation). It never invents external song titles or scrapes external catalogs.
