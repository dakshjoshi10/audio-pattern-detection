# Automated Test Results (Phase 1–10)

- **Test Runner:** `pytest 8.4.2`
- **Python Environment:** `Python 3.11.15` (`.venv` full local + isolated lightweight `requirements.txt` venv) on `macOS` (`darwin`)
- **Latest Clean Isolated Cloud `requirements.txt` Verification (`Python 3.11.15`, `pip install --no-cache-dir -r requirements.txt` with `--only-binary` enforcement, zero `torch`/`transformers`/`faster-whisper`/`flask`):**
  - `pip check`: `No broken requirements found` (`numpy==2.4.6`, `scipy==1.17.1`, `librosa==0.11.0`, `numba==0.68.1`, `llvmlite==0.50.0`, `scikit-learn==1.9.1`, `pandas==2.3.3`, `pyarrow==26.0.1`, `soundfile==0.13.1`, `soxr==1.2.0`, `pillow==13.0.0`, `psutil==7.2.2`, `weasyprint==70.0`, `streamlit==1.68.0`, plus pure-Python `pyloudnorm==0.1.1` and `langid==1.1.6`).
  - `uv pip compile requirements.txt --python-platform x86_64-manylinux_2_28` resolved cleanly with precompiled binary wheels for **both** Python `3.11` (`75` packages) and Python `3.14` (`79` packages).
  - Isolated `AppTest` + E2E Yaman DSP/Pitch/Quality/Raag/Wellness + PDF/Excel/Batch Excel verification (macOS ARM64): **All `13` pages rendered with `0` exceptions** (`startup=6.45 s`, `pipeline=14.04 s`, `rss_peak=655.2 MB`).
  - Cloud-compatible pytest suite inside isolated `requirements.txt` env (`test_audio_loader`, `test_exports_pipeline`, `test_future_interfaces`, `test_phase5_raag`, `test_phase7_wellness`, `test_phase10_cloud_readiness`, `test_quality_analysis`, `test_rhythm_pitch`, `test_signal_analysis`): **`37 passed, 0 failed` in `42.00 s`**.
- **Latest `.venv` Phase 10 Readiness Run (`.venv/bin/pytest -v tests/test_phase10_cloud_readiness.py`):** **`6 passed, 0 failed` in `6.21 s`**.
- **Previous Full `.venv` Standalone + Local AI Run (`.venv/bin/pytest -v --ignore=tests/test_phase8_platform.py`):** **`55` passed, `0` failed, `0` skipped** in **`78.68 s` (`0:01:18`)**.
- **Previous Phase 8 Full-Platform Run (`.venv/bin/pytest -v` against local PostgreSQL `audio_pattern_detection_test` + Redis `127.0.0.1:6379`):** **`55` passed, `0` failed, `0` skipped** in **`92.74 s` (`0:01:32`)**

## Phase 10 Cloud Readiness Test Cases Added (`tests/test_phase10_cloud_readiness.py`)

| Test Case | Status | Verified Behavior |
| --- | --- | --- |
| `test_default_cloud_standalone_config` | PASSED | Verifies `AppConfig()` defaults cleanly to `APP_MODE=standalone`, `EXECUTION_PROFILE=cloud_lightweight`, and disabled heavy separation/ASR |
| `test_all_13_standalone_pages_importable` | PASSED | Imports all 13 standalone Streamlit page modules and verifies callable `render()` without Flask/SQLAlchemy/PyTorch dependencies |
| `test_graceful_fallback_when_neural_packages_missing` | PASSED | Blocks `torch`, `torchaudio`, `transformers`, `faster_whisper`, and `ctranslate2`; verifies clean `ModelUnavailableError`, uninterrupted DSP/Quality/Pitch/Wellness pipeline completion, and clean separation fallback |
| `test_standalone_excel_batch_and_archive_roundtrip` | PASSED | Verifies standalone single & batch `.xlsx` workbooks (`generate_excel_report`, `generate_batch_excel_report`) and Pydantic JSON archive roundtrip |
| `test_raag_pdf_and_excel_exporters_handle_populated_raag` | PASSED | Verifies PDF (`WeasyPrint`) and Excel (`OpenPyXL`) exports on populated Raag analyses (`supervised_classifier_status`, `swara`, and optional segment scores) |
| `test_gitignore_contains_mandatory_privacy_exclusions` | PASSED | Verifies `.gitignore` excludes `.venv/`, `.env`, `Audio_Pattern_Detection_Simple_Design.docx`, `data/private_storage/`, `data/datasets/`, `tmp/`, `*.wav`, and `*.safetensors` |

## Phase 8 Integration Test Cases Added (`tests/test_phase8_platform.py`)

| Test Case | Status | Verified Behavior |
| --- | --- | --- |
| `test_alembic_upgrade_downgrade_roundtrip_on_test_db` | PASSED | Verifies full `alembic upgrade head` -> `downgrade base` -> `upgrade head` migration roundtrip against PostgreSQL |
| `test_argon2id_jwt_expiration_fail_closed_and_storage_traversal` | PASSED | Verifies Argon2id hashing, fail-closed startup without DB/secret, JWT expiry rejection, and directory-traversal/cross-user storage rejection |
| `test_full_platform_auth_rbac_upload_celery_reports_and_isolation` | PASSED | Verifies register (non-escalating), Argon2id login, refresh token rotation & reuse family revocation, admin RBAC boundary (`403`), upload + per-user SHA-256 deduplication, IDOR `404` isolation, Celery execution, batch upload/XLSX, persistent playlists/preferences, Indic-shaped PDF (`pypdfium2`), OpenPyXL formula sanitization, admin stats, and song/account deletion |
| `test_login_rate_limiter_enforced_in_redis` | PASSED | Verifies live Redis sliding-window login throttle enforces HTTP `429` |
| `test_job_cancellation_retry_and_lyrics_revision_persistence` | PASSED | Verifies queued job cancellation, retry (`retry_count=1`), transcription edit revision 2, and machine restore revision 3 in PostgreSQL |
| `test_standalone_mode_has_no_db_or_redis_dependency` | PASSED | Verifies `APP_MODE=standalone` uploads, analyzes, and generates Gujarati PDF + single/batch Excel reports cleanly without PostgreSQL or Redis |

## Phase 7 Test Cases Added (`tests/test_phase7_wellness.py`)

| Test Case | Status | Verified Behavior |
| --- | --- | --- |
| `test_wellness_research_catalog_integrity_and_citations` | PASSED | Verifies all `18` curated research records have verified PubMed/Crossref provenance, valid DOIs/HTTPS URLs, valid Levels A–D, explicit safety statement, and zero broken `raag_research_links` references |
| `test_evidence_classification_levels_and_claim_downgrades` | PASSED | Verifies Levels A–D definitions, therapist-delivered therapy (`R02`) -> `Level D` passive playback downgrade, null meta-analysis (`R8`) -> `Level D`, disease-cure rejection -> `Level D`, surgical context mismatch (`R05`) -> `Level D`, Level C non-upgrade, and direct-evidence retention (`R07`, `R9`) |
| `test_raag_wellness_unstudied_vs_conditional_and_low_tonic_suppression` | PASSED | Verifies unstudied Raags (`h_yaman`) report `"Insufficient verified research evidence"`, conditional lookup for `h_bhairavi` links `R9`/`R8` cleanly, and low tonic reliability (`< 0.35`) suppresses Raag links |
| `test_listening_context_suitability_and_silence_rejection` | PASSED | Verifies slow/calm acoustics rank `Relaxation`/`Sleep preparation` above `Exercise`, fast/loud acoustics rank `Exercise` above `Sleep preparation`, missing AI modules populate `missing_information`, and silent WAV returns `UNABLE_TO_DETERMINE` |
| `test_private_library_recommendations_and_preferences` | PASSED | Verifies empty library returns `[]` (no fabricated external tracks) and private session ranking responds consistently to energy/tempo/context `UserListeningPreferences` |
| `test_wellness_safety_exports_and_session_isolation` | PASSED | Verifies educational disclaimer presence, zero cure/prescribe language, JSON & formula-safe CSV wellness exports, independent `run_wellness_on_existing` execution, and strict cross-session artifact isolation/deletion |
| `test_phase6_audit_forced_language_and_noncommercial_policy` | PASSED | Verifies `ALLOW_NONCOMMERCIAL_MODELS=false` disables NLLB-200 cleanly and manual Whisper `language_hint` sets `language_probability=None` (`language_selection_mode="manual_forced"`) |

## Phase 6 Test Cases Added (`tests/test_phase6_lyrics.py`)

| Test Case | Status | Verified Behavior |
| --- | --- | --- |
| `test_silence_instrumental_and_hallucination_rejection` | PASSED | Rejects silence, static `440 Hz` sine tone, and low vocal activity tracks; distinguishes intra-segment degenerate n-gram loops from musical chorus repetition |
| `test_real_english_hindi_gujarati_whisper_inference_and_metrics` | PASSED | Runs live Faster-Whisper inference across English (`WER <= 0.10`), Hindi Devanagari (`CER <= 0.30`), Gujarati native script (`gujarati-ct2`), and mixed EN+HI concatenated audio (`mixed_language_detected=True`) |
| `test_language_detection_mixed_non_target_preservation_and_editing` | PASSED | Preserves non-EN/HI/GU languages (`fr`), identifies code-switching candidates, saves user edits preserving original `machine_full_text`, sets `stale_downstream=True`, and restores machine transcripts |
| `test_translation_all_six_directions_and_model_fallback` | PASSED | Verifies direct zero-pivot CTranslate2 NLLB-200 translation across all 6 pairs (`en->hi`, `en->gu`, `hi->en`, `hi->gu`, `gu->en`, `gu->hi`) with exact timestamps and clean missing-model fallback |
| `test_lyrical_sentiment_themes_exports_and_pipeline_isolation` | PASSED | Verifies XLM-RoBERTa `Mixed` sentiment, 14-theme heuristic matching with evidence IDs, CSV formula-injection sanitization, UTF-8 `.srt`/`.vtt`/`.lrc`/JSON/CSV exports, ASR fault isolation, cross-session boundary, and deletion |

## Phase 5 Test Cases Added (`tests/test_phase5_raag.py`)

| Test Case | Status | Verified Behavior |
| --- | --- | --- |
| `test_reference_catalog_integrity_and_tradition_separation` | PASSED | Verifies 40 unique entries (20 Hindustani + 20 Carnatic), distinct same-name entries (`h_bhairavi` vs `c_bhairavi`), and zero forced Hindustani `vadi`/`samvadi` keys on Carnatic entries |
| `test_tonic_estimation_and_manual_override` | PASSED | Verifies automatic multi-cue tonic estimation on `C3` (`130.81 Hz`) with drone plus exact Hz & note-name (`G3`) manual overrides |
| `test_tonic_transposition_invariance_and_swara_conversion` | PASSED | Verifies spectral drone subtraction recovers non-drone Swaras (`M`, `D`), and transposed `C3` / `G3` Yaman renderings match `h_yaman` identically |
| `test_pakad_dtw_speed_invariance` | PASSED | Verifies circular Swara subsequence DTW aligns time-stretched phrases (`similarity >= 0.85`) |
| `test_instrumental_melody_and_open_set_rejections` | PASSED | Verifies HPSS instrumental melody + percussion recovery (`h_bhairav`), and clean `UNABLE_TO_DETERMINE` rejection of silence, white noise, single `440 Hz` sine tone (`insufficient_melodic_evidence`), and 12-tone chromatic sequences (`non_raag_or_unknown`) |
| `test_multiple_raag_segmentation_and_pipeline_exports` | PASSED | Verifies 24s two-section track segmentation, medley `PARTIAL` promotion, JSON/CSV export consistency, and on-demand Carnatic rerun via `run_raag_on_existing` |
| `test_supervised_training_pipeline_end_to_end_smoke` | PASSED | Verifies end-to-end execution of `build_feature_table_from_manifest` (`artist_id` disjoint split), `train_baseline_classifier`, and `evaluate_raag_model` |

## Phase 4 Test Cases Added (`tests/test_phase4_vocal.py`)

| Test Case | Status | Verified Behavior |
| --- | --- | --- |
| `test_hdemucs_model_loads_and_separates_synthetic_mix` | PASSED | Loads `HDEMUCS_HIGH_MUSDB_PLUS` (44.1 kHz), separates 5 stems (`vocals`, `drums`, `bass`, `other`, `instrumental`), verifies duration/validity/WAV reads and finite SI-SDR |
| `test_vocal_pitch_vibrato_and_segments_on_synthetic_vocal` | PASSED | Extracts `pYIN` F0 (~261.6 Hz), voiced duration, V/A ratio (>3 dB), periodic vibrato (rate 4–7 Hz, extent >=35c), 1.5s segments, and lead/backing disclaimer |
| `test_pitch_correction_indicators_quantized_vs_smooth_and_gates` | PASSED | Quantized stepped vocal -> `Possible evidence of pitch correction` (never `Strong`); smooth glide -> `No strong evidence detected`; full mix -> `Unable to determine` |
| `test_silence_noise_and_duration_limit_rejection` | PASSED | Rejects silence, white noise, and tracks exceeding `max_duration_sec` |
| `test_separation_failure_fallback_and_stem_cleanup_isolation` | PASSED | Separation failure falls back cleanly; on-demand separation succeeds; JSON/CSV exclude OS paths; deleting song deletes original + all stems; cross-session isolation enforced |

## Phase 3 Audit Regression Tests Added (`tests/test_phase3_ai.py`)
- `test_supported_label_maps_exist_in_ast_config`, `test_real_end_to_end_ast_and_clap_inference`, `test_unknown_class_handling_on_pure_sine_and_silence`, `test_multilabel_and_instrument_no_tabla_substitution` (updated to assert `raw_model_scores` & `inferred_associations`), `test_offline_unavailability_and_partial_pipeline_failure`, `test_recommendation_consistency_high_vs_calm`, `test_similarity_matrix_and_cosine`, and `test_incompatible_embedding_spaces_never_compared_directly`.

## Note on Evaluation Data
- Controlled synthetic signals verify DSP and mathematical indicator implementations; they are **not** claimed as real-world Auto-Tune accuracy benchmarks. Real-world accuracy requires the labelled corpus described in [PITCH_CORRECTION_VALIDATION_PLAN.md](PITCH_CORRECTION_VALIDATION_PLAN.md).
