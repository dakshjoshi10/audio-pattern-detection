# Phase 9 Supervised Raag Training Plan (CompMusic `Zenodo 7278505`)

> **Download Policy Compliance:** Per Phase 5–7 guardrails (`> 2 GB` dataset download block), `Zenodo 7278505` has **NOT** been downloaded yet. This plan prepares exact, verified metadata and resource budgets prior to future explicit user approval.

## 1. Verified Dataset Specifications (`10.5281/zenodo.7278505`)
- **Dataset:** CompMusic *Indian Art Music Raga Recognition Dataset (features)* (MTG-UPF).
- **Archive & Size:** Single zip file (`Indian Art Music Raga Recognition Dataset (features).zip`), exact verified size **`3,445.15 MiB` (`3.36 GiB`)** compressed; reserve **~9–12 GB free disk** for download + unzipping + derived splits.
- **License:** **CC BY 4.0** (Attribution required in [LICENSES.md](file:///Users/dakshjoshi/Desktop/PROJECT-2/LICENSES.md) upon ingestion).
- **Companion Raw Audio (`Zenodo 7278510`):** Verified as **`restricted`** (`files: []` publicly). Raw audio is NOT required for Phase 9 because `Zenodo 7278505` supplies pre-extracted melodic contours and annotations directly.
- **Contents & Traditions:**
  - **Carnatic (`CMD`):** Pre-extracted predominant pitch contours, annotated tonic frequencies (`Hz`), Raag labels, `nyas`/`tani` segment markers, and artist/concert metadata.
  - **Hindustani (`HMD`):** Pre-extracted predominant pitch contours, annotated tonic frequencies (`Hz`), Raag labels, and artist/concert metadata.

## 2. Reproducible Ingestion & Preprocessing Pipeline
Implemented scaffolding in [training/prepare_raag_dataset.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/training/prepare_raag_dataset.py) and [training/train_raag_classifier.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/training/train_raag_classifier.py):
1. **Sa-Relative Normalization:** Convert `f0_hz` contours using each recording's annotated ground-truth `tonic_hz` (`1200 * log2(f0_hz / tonic_hz)`), removing singer/instrument key bias.
2. **Feature Set (`engines/raag_features.py`):** Continuous cent-histogram bins, discrete Swara occupancy (`S, r, R, g, G, m, M, P, d, D, n, N`), Swara transition matrices, Aaroha/Avaroha directional interval bigrams, and phrase-level summary vectors.
3. **Separate Per-Tradition Pipelines:** Train strictly separate Hindustani (`HMD`) and Carnatic (`CMD`) classifiers so identical names (e.g., *Bhairavi*, *Todi*) never leak across traditions.
4. **Recording & Artist-Disjoint Splits:** Split strictly via `GroupShuffleSplit` keyed on `(artist_id, concert_id, recording_id)` so excerpts from the same performance—or ideally the same artist—never appear in both training and held-out test folds.

## 3. Baseline Models & Open-Set Rejection Calibration
1. **Stage A (Interpretable CPU Baselines):** `HistGradientBoostingClassifier`, calibrated `LinearSVC` / `RBF-SVC`, and balanced `RandomForestClassifier` trained on windowed contour features.
2. **Stage B (Sequence Architecture, Optional):** Compact 1D-CNN / BiGRU over cent-bin sequences compared strictly against Stage A on macro-F1.
3. **Open-Set Rejection:** Hold out an out-of-distribution negative set (Western pop/instrumental tracks + minor Raag tail classes) to calibrate max-logit / entropy rejection thresholds (`Unknown Raag` / `Non-Raag music`) targeting >=90% precision on non-Raag rejection rather than closed-set accuracy alone.

## 4. Estimated Apple Silicon CPU Compute & Memory Budget
- **Feature Ingestion & Windowing (`3.36 GiB` compressed features):** Estimated `~1.2–2.2 GB` peak RAM (streaming chunked parsing per concert CSV/JSON) and **~10–25 minutes** on M-series CPU.
- **Classical Baselines (`RandomForest` / `HistGB` / `SVM`):** Typically **`< 1.5 GB` RAM** and **~1–8 minutes** per tradition on Apple Silicon CPU.
- **Evaluation Reporting:** Report top-1 accuracy, top-3 accuracy, macro-F1, per-class precision/recall, full confusion matrix, artist-disjoint test split metrics, and open-set unknown AUROC—never closed-set or synthetic scale accuracy.
