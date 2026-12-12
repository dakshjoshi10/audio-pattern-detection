# Raag Supervised Training & Evaluation Pipelines (Phase 5+)

This directory contains the reproducible dataset preparation, baseline training, and held-out evaluation scripts for Hindustani and Carnatic Raag classification:

1. `prepare_raag_dataset.py`: Validates an audio manifest CSV, extracts 41-dim tonic-normalized melodic features (`engines/raag_features.py`), and generates artist/recording-disjoint `train` / `val` / `test` splits (`GroupShuffleSplit` on `artist_id`).
2. `train_raag_baseline.py`: Trains a class-balanced CPU baseline (`RandomForestClassifier`, `SVC`, or `HistGradientBoostingClassifier`) separately per tradition (`Hindustani` vs `Carnatic`).
3. `evaluate_raag_model.py`: Computes Top-1 accuracy, Top-3 accuracy, Macro-F1, per-class precision/recall, confusion matrix, and confidence-threshold unknown-rejection rates on held-out splits.

## Usage (Once an Appropriately Licensed Audio Corpus is Provided)
```bash
python training/prepare_raag_dataset.py --manifest path/to/manifest.csv --output-dir data/processed_raag --seed 42
python training/train_raag_baseline.py --features data/processed_raag/raag_features.csv --out-dir models/raag --tradition Hindustani
python training/evaluate_raag_model.py --features data/processed_raag/raag_features.csv --model models/raag/raag_baseline_hindustani_random_forest.joblib --tradition Hindustani
```

## Governance Rules
- Separate train/validation/test splits by artist and recording to prevent leakage.
- Record dataset source, license (`Saraga` is `CC BY-NC-SA 4.0`, `CompMusic IAM audio` is restricted-access), and attribution before training.
- Never train exclusively on synthetic scales and claim real-world Raag accuracy.
