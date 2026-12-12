# Phase 5: Raag & Indian Classical Music Intelligence Architecture

> **Scientific Honesty Notice:** Phase 5 provides a computational **reference-based experimental Raag analysis pipeline** (tonic estimation, predominant melody extraction, continuous Sa-relative Swara analysis, DTW Pakad/Aroha/Avaroha phrase matching, and sliding-window segmentation) alongside a complete **supervised training pipeline** (`training/`). No supervised classifier weights are bundled or fabricated because open-access labelled Indian classical audio datasets meeting the Phase 5 storage and licensing constraints are not yet supplied.

## 1. Modular Engine Architecture

```
Audio (Full Mix / Harmonic HPSS / Phase 4 Isolated Vocal)
   │
   ├──▶ engines/melody_extraction.py     (pYIN F0 contour, voicing reliability, octave-jump mitigation)
   ├──▶ engines/tonic_estimation.py      (4-octave CQT harmonic salience + drone constancy + F0 support / Manual Sa)
   ├──▶ engines/swara_analysis.py        (1200*log2(F0/Sa), 20c continuous histogram, 12-Swara occupancy, 12x12 transitions, ornaments)
   ├──▶ engines/raag_features.py         (41-dim tonic-normalized feature vector for ML pipelines)
   ├──▶ engines/pakad_matching.py        (Circular pitch-class subsequence DTW over Aroha/Avaroha/Pakad)
   ├──▶ engines/raag_classifier.py       (Reference-based scoring + open-set non-Raag rejection; supervised hook)
   └──▶ engines/raag_segmentation.py     (Overlapping windows, temporal smoothing, experimental transition markers)
          │
          ▼
   engines/raag_detection.py             (analyze_raag -> RaagIntelligenceResult)
```

All engines in `engines/` operate cleanly on NumPy arrays and Pydantic schemas (`core/schemas.py`) without importing Streamlit, allowing direct reuse by future Flask REST workers.

## 2. Reference Catalogue vs. Classifier Coverage

- **Verified Catalogue Coverage ([data/raag_references/raag_catalog.json](file:///Users/dakshjoshi/Desktop/PROJECT-2/data/raag_references/raag_catalog.json)):** 40 entries (**20 Hindustani**, **20 Carnatic**) compiled with English, Hindi, and Gujarati names, musical tradition separation, relative Swaras, Aroha/Avaroha sequences, reference phrases/Pakads, tradition-appropriate important notes (`vadi`/`samvadi`/`nyas` for Hindustani; `jeeva_swaras`/`nyas` without forcing Hindustani terms for Carnatic), distinguishing characteristics, traditional time context (documented strictly as cultural context, never medical evidence), and source notes.
- **Supervised Classifier Coverage:** `0` trained classes (`supervised_model_status = "not_trained_labelled_dataset_required"`). Candidate rankings come strictly from transparent rule/DTW reference matching and are explicitly labelled as **heuristic similarity scores**, never calibrated probabilities.

## 3. Open-Set Rejection & Non-Raag Safeguards

Western pop/EDM, random noise, pure sine tones, percussion solos, or chromatic/atonal signals are rejected rather than forced into a Raag label using explicit rejection gates in [engines/raag_classifier.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/raag_classifier.py):
- Insufficient voiced frames (`< 8`) or fewer than `4` discrete note events -> `insufficient_melodic_evidence`
- Active pitch-class set `< 3` Swaras (e.g., pure tone / monotone drone) -> `insufficient_melodic_evidence`
- Chromatic saturation (`>= 10` active Swaras) -> `non_raag_or_chromatic`
- Best reference-matching score below rejection threshold (`< 0.52`) -> `unknown_or_out_of_catalog`

## 4. Wellness & Cultural Boundaries

Traditional performance-time notes (Prahar / cultural context) are included purely as descriptive musicological reference fields. Phase 5 makes **zero** medical, therapeutic, or diagnostic claims and keeps Phase 6–8 modules (`wellness_engine.py`, `lyrics_extraction.py`, `translation.py`) in their honest `Not configured` state.
