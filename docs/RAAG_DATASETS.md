# Raag Datasets Research, Licenses & Blocker Assessment

## 1. Datasets Investigated

| Dataset / Resource | Custodian / Source | Scope | License / Access Terms | Size | Decision in Phase 5 |
| --- | --- | --- | --- | --- | --- |
| **Saraga v1.5 (Hindustani & Carnatic)** via `mirdata` | MTG UPF (CompMusic) | 108 Hindustani (~43.6h, 61 raags) + 249 Carnatic (~52.7h, 96 ragas), tonic + contour + section annotations | **CC BY-NC-SA 4.0** (strictly non-commercial, ShareAlike) | **~18.5 GB** total (`4.1 GB` Hind + `14.4 GB` Carnatic) | **Not downloaded.** Exceeds Phase 5 `2 GB` guardrail and prohibits commercial redistribution; ideal academic benchmark if user explicitly supplies storage. |
| **CompMusic IAM Raga Recognition Audio** | MTG UPF (Zenodo `10.5281/zenodo.7278510`) | Full-length concert recordings (30 Hindustani + 40 Carnatic ragas) | **Restricted access** on Zenodo (requires access request) | Multi-GB audio archive | **Not downloaded.** Gated audio access; reviewed metadata/methodology only (`zenodo.7278505`). |
| **Prasar Bharati / Dunya / Private Concert Corpora** | Various broadcasters / archives | Authentic concert recordings | All rights reserved / bespoke institutional terms | N/A | **Not used.** Cannot redistribute or fetch without explicit user consent & licensing. |
| **Curated Musicological Catalogue (Metadata)** | Repository asset ([data/raag_references/raag_catalog.json](file:///Users/dakshjoshi/Desktop/PROJECT-2/data/raag_references/raag_catalog.json)) | 40 Raag specs (20 Hindustani, 20 Carnatic) | Repository reference metadata (no audio redistributed) | `< 100 KB` | **Used.** Drives reference-based Pakad/Aroha/Avaroha candidate matching and UI catalogue. |

## 2. Software Libraries Evaluated & Rejected for Licensing
- **`essentia` / `compiam`:** Provide research algorithms for Indian art music tonic & pitch analysis, but are distributed under **AGPL-3.0-or-later**. Excluded from `.venv` to preserve permissive MIT/BSD/ISC/Apache compatibility.

## 3. Impact on Supervised Classification (Current Blocker & Phase 6 Audit)
Because **zero** appropriately licensed, unrestricted real-world annotated Raag audio corpora under `2 GB` are available offline in the workspace, Phase 5 (re-audited during Phase 6):
1. Implements the complete reproducible dataset prep, artist-disjoint splitting, training, and evaluation pipeline in [training/](file:///Users/dakshjoshi/Desktop/PROJECT-2/training/README.md).
2. Explicitly leaves `supervised_model_status = "not_trained_labelled_dataset_required"`.
3. Refuses to train a classifier on synthetic sine scales and report fake real-world Raag accuracy.

### Phase 6 Audit of Zenodo Feature Subsets
- **CompMusic IAM Raga Recognition Dataset (features) (`Zenodo 7278505`):** Open access (`CC-BY-4.0`), includes pitch contours, tonic, `nyas`/`tani` segments, and CMD (Carnatic) / HMD (Hindustani) metadata, **but is packaged as a single indivisible `3,445.15 MiB` (`3.36 GiB`) zip archive** (`Indian Art Music Raga Recognition Dataset (features).zip`), exceeding the 2 GB automatic download cap without user approval.
- **CompMusic IAM Audio (`Zenodo 7278510`):** Remains **`restricted`** (`files: []`).
- **Saraga v1.5 (`Zenodo 4301737`):** Open access (`CC-BY-NC-SA 4.0`), packaged as `saraga1.5_hindustani.zip` (`3,918.81 MiB`) + `saraga1.5_carnatic.zip` (`13,710.62 MiB`).
- **Recommended Future Supervised Training Strategy:** With explicit user storage approval (>3.5 GB disk), ingest `Zenodo 7278505` pitch-contour features directly into `training/prepare_raag_dataset.py` using artist/concert-disjoint `GroupShuffleSplit`, train per-tradition baseline classifiers (`RandomForest`/`HistGB`), calibrate `unknown` open-set thresholds on out-of-set Western/pop recordings, and then engage musicologist verification of [raag_catalog.json](file:///Users/dakshjoshi/Desktop/PROJECT-2/data/raag_references/raag_catalog.json) (`40/40` entries currently marked `curated_baseline_pending_musicologist_review`).
