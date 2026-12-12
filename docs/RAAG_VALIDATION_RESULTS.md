# Phase 5 Raag Validation Results & Honest Blockers

## 1. Summary of Verification Scope
Phase 5 testing covers two clearly separated categories:
1. **Technical & Mathematical Verification (Automated):** Executed with `pytest` using controlled synthetic melodic signals, transposed renderings, polyphonic drone mixes, drum-transient mixes, silence, white noise, chromatic sequences, multi-section synthetic medleys, and a full synthetic manifest smoke test of `training/`.
2. **Real-World Classification Accuracy (Blocked Pending Dataset):** Zero unrestricted real-world annotated Hindustani/Carnatic audio corpora (`< 2 GB`) were available locally (`Saraga v1.5` is `~18.5 GB` CC BY-NC-SA 4.0; `CompMusic IAM` audio on `zenodo.7278510` is restricted access). Therefore **no real-world Top-1 / Top-3 / Macro-F1 numbers are claimed or fabricated**.

## 2. Automated Technical Validation Outcomes
- **Catalogue Integrity:** Verified 40 unique entries (20 Hindustani + 20 Carnatic), strict same-name separation (`h_bhairavi` vs `c_bhairavi`), and zero forced Hindustani `vadi`/`samvadi` keys on Carnatic Ragas.
- **Tonic Estimation & Manual Override:** Verified multi-cue harmonic salience + drone estimation on `C3` (`130.81 Hz`) and exact Hz / note-name (`G3`) manual overrides.
- **Predominant Melody Over Tanpura Drone:** Verified spectral background subtraction (`drone_fg` recovery) recovers non-drone Swaras (such as *Tivra Madhyam* `M` and *Shuddha Dhaivat* `D` in *Yaman*) when continuous `Sa-Pa` drones attenuate raw `pYIN` periodicity.
- **Transposition Invariance:** Verified identical relative Swara classification across `C3` (`130.81 Hz`) and `G3` (`196.00 Hz`) renderings of a *Yaman* phrase.
- **DTW Speed Invariance:** Verified subsequence DTW aligns time-stretched phrases cleanly (`similarity >= 0.85`).
- **Instrumental + Percussion Recovery:** Verified HPSS harmonic separation suppresses simulated drum transients to recover *Bhairav* phrase structure.
- **Open-Set Rejection:** Verified silence, white noise, single-frequency `440 Hz` sine tone (`insufficient_melodic_evidence`), and 12-tone chromatic sequence (`non_raag_or_unknown`) never force a false Raag match.
- **Multiple-Raag Timeline & Exports:** Verified sliding-window segmentation on a 24s two-section synthetic track, JSON/CSV export consistency, and on-demand Carnatic rerun via `run_raag_on_existing`.
- **Training Pipeline Smoke Test:** Verified `build_feature_table_from_manifest` (`artist_id` disjoint split via `GroupShuffleSplit`), `train_baseline_classifier`, and `evaluate_raag_model` end-to-end.

## 3. Unresolved Blocker to Supervised Scientific Evaluation
To transition the supervised classifier from `not_trained_labelled_dataset_required` to empirically evaluated real-world accuracy:
1. Supply an approved annotated recording manifest (`manifest.csv` referencing user-licensed recordings or downloaded Saraga tracks).
2. Run `python -m training.prepare_raag_dataset`, `python -m training.train_raag_baseline`, and `python -m training.evaluate_raag_model`.
3. Record actual held-out Top-1, Top-3, Macro-F1, per-class P/R, and confusion matrices here.
