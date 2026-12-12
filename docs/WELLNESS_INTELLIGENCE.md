# Phase 7 Music & Wellness Research Intelligence

## 1. Scope & Educational Purpose
Phase 7 ([engines/wellness_engine.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/wellness_engine.py), [engines/evidence_evaluation.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/evidence_evaluation.py)) connects **actually computed** acoustic features, optional AI classifications, conditional Raag candidates, and optional lyrical NLP context to a **curated, DOI/PMID-verified research catalog** ([data/wellness_research/research_catalog.json](file:///Users/dakshjoshi/Desktop/PROJECT-2/data/wellness_research/research_catalog.json)) and explainable listening-context heuristics ([engines/recommendation_engine.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/recommendation_engine.py)).

> **Educational-Use Notice:** "This platform provides educational music analysis and research-informed listening suggestions. It does not provide medical diagnosis, treatment or guaranteed health benefits."

## 2. Core Architecture
1. **No Mandatory Heavy Models / External Calls:** Reuses already-computed `AnalysisReport` measurements (`signal`, `rhythm`, `quality`, `mood`, `genre`, `instruments`, `vocal_intelligence`, `raag_intelligence`, `lyrical_sentiment`, `lyrical_themes`). Zero new neural weights downloaded (`~0.26 ms` latency, `+0.2 MB` incremental RSS).
2. **Evidence Grading Separation ([engines/evidence_evaluation.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/evidence_evaluation.py)):** Assigns project-internal claim-specific levels (`Level A` through `Level D`) that explicitly downgrade clinical music-therapist protocols (`R02`), surgical inpatient trials outside context (`R05`/`R06`), null/very-low GRADE meta-analyses (`R03`/`R08`/`R15`), and disease-cure queries (`Level D`).
3. **Raag Uncertainty Propagation:** Because Phase 5 supervised Raag training currently has `0` trained classes (`supervised_model_status = "not_trained_labelled_dataset_required"`), wellness lookups for predicted Raags are tagged `is_conditional=True` and automatically suppressed when tonic (`Sa`) reliability `< 0.35` (unless manually overridden) or melodic evidence is insufficient.
4. **Hindustani vs. Carnatic Separation & Unstudied Raags:** Distinguishes identically named Raags across traditions (e.g., `h_bhairavi` vs. `c_bhairavi`, `h_todi` vs. `c_todi`). Raags with no verified clinical/experimental study in the catalog (`37/40` entries) explicitly show `"Insufficient verified research evidence"`.
5. **Private Session Recommendations:** `recommend_from_library(...)` ranks ONLY tracks already uploaded within the active user's private session (`reports` dictionary + `UserListeningPreferences`), never inventing external titles or collecting health/psychiatric history.

## 3. UI & Export Integration
- Upgraded [pages/wellness_research.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/pages/wellness_research.py) across 7 sections in English, Hindi (`hi`), and Gujarati (`gu`).
- Added independent execution helper `run_wellness_pipeline_on_existing_report(...)` in [core/pipeline.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/core/pipeline.py) and [backend/services.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/backend/services.py) so Phase 7 updates do not re-run expensive Phase 1–6 models.
- Integrated structured `wellness_intelligence` fields, disclaimer, Raag uncertainty notes, and research IDs into [reports/exporters.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/reports/exporters.py) (JSON & formula-injection-safe UTF-8 CSV).
