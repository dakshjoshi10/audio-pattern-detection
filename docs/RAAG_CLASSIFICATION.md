# Raag Classification Methodology & Open-Set Recognition

Implementation: [engines/raag_classifier.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/raag_classifier.py), [engines/pakad_matching.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/pakad_matching.py), [engines/raag_features.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/raag_features.py)

## 1. Dual Architecture: Reference-Based Experimental Engine + Supervised ML Hook

| Mode | Implementation | Coverage | Honest Status |
| --- | --- | --- | --- |
| **Reference-Based Experimental Engine** | Active default in `classify_raag_reference_based()` | 40 catalogued Raags (20 Hindustani, 20 Carnatic) | **Experimental (`heuristic_score`, NOT a calibrated probability)** |
| **Supervised Baseline Classifier** | Full pipeline in [training/](file:///Users/dakshjoshi/Desktop/PROJECT-2/training/README.md) (`RandomForest`, `SVC`, `HistGradientBoosting`) | `0` bundled classes | **Pending (`not_trained_labelled_dataset_required`)** — awaiting unrestricted labelled recordings |

## 2. Reference-Based Candidate Scoring (Never Scale-Membership Alone)
Each catalogued Raag is scored with a transparent 4-component composite heuristic:
1. **Swara Alignment (`0.35`):** In-scale occupancy energy vs. penalized out-of-scale (*Varjit* / disallowed note) occupancy (`in_energy - 1.35 * out_energy`) combined with active scale coverage.
2. **Directional Aroha / Avaroha Grammar Alignment (`0.30`):** Evaluates empirical note-to-note transitions separately for ascending (`Δcents > +20c`) and descending (`Δcents < -20c`) movements against curated Aroha/Avaroha digraphs.
3. **Subsequence DTW Pakad & Phrase Matching (`0.25`):** Circular pitch-class Dynamic Time Warping (`subsequence_dtw_distance`) over discrete Swara event streams, tolerating speed/tempo stretching and transposition invariance.
4. **Vadi / Samvadi / Jeeva / Nyas Prominence (`0.10`):** Tradition-specific resting/focal note weights without forcing Hindustani terminology onto Carnatic Ragas.

## 3. Open-Set Rejection & Ambiguity States
Non-Raag tracks (pop/EDM, speech, pure sine tones, white noise, chromatic saturation) are explicitly rejected instead of forced into a Raag class:
- `< 4` note events or `< 3` active Swaras -> `insufficient_melodic_evidence`
- `>= 10` active Swaras (>= 4% occupancy each) -> `non_raag_or_unknown`
- `top1.score < 0.52` -> `unknown_raag_or_non_raag`
- `top1.score - top2.score < 0.04` -> `multiple_plausible_candidates` (`ModuleStatus.PARTIAL`)

## 4. Training Pipeline Summary (`training/`)
- [training/prepare_raag_dataset.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/training/prepare_raag_dataset.py): Validates manifests, normalizes relative to annotated or estimated tonic, extracts the 41-dim vector `FEATURE_NAMES`, and uses `GroupShuffleSplit` on `artist_id` (falling back safely to `recording_id`) so recordings/excerpts from the same artist never leak across train/val/test.
- [training/train_raag_baseline.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/training/train_raag_baseline.py): Trains class-balanced `RandomForestClassifier`, `SVC`, or `HistGradientBoostingClassifier` with fixed random seed (`42`) and metadata provenance.
- [training/evaluate_raag_model.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/training/evaluate_raag_model.py): Computes Top-1, Top-3, Macro-F1, per-class precision/recall, confusion matrix, and probability-threshold unknown rejection rate.
