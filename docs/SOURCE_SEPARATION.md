# Source Separation Architecture & Model Evaluation

## 1. Candidate Evaluation

| Candidate | Package / Source | License | Maintenance Status | Weight Size | Python 3.11 / ARM64 / Linux CPU | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **`torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS`** | Official PyTorch `torchaudio==2.11.1` | **BSD-2-Clause** (code); Meta Hybrid Demucs research weights | **Actively maintained** as part of official PyTorch/torchaudio | **319.19 MiB** (`334,697,255` bytes) | Yes (CPU + Apple Silicon MPS verified; zero downgrades to `torch==2.15.0`) | **SELECTED.** Eliminates dependency on the archived `facebookresearch/demucs` repo while providing Hybrid Demucs 4-stem separation at `44.1 kHz`. |
| **`facebookresearch/demucs`** | Standalone `demucs` package | MIT | **Archived on 1 January 2025** | ~320 MB+ | Maintenance risk with newer PyTorch/Python releases | **Rejected.** Upstream repository archived; replaced by official `torchaudio` HDemucs pipeline. |
| **Open-Unmix (`openunmix`)** | `openunmix==1.3.0` | MIT code (`umxhq` MIT; `umxl` CC-BY-NC-SA-4.0) | Reference implementation; low feature churn | ~140–150 MB | Compatible, but lower separation SDR than Hybrid Demucs | **Not selected.** Kept as a lighter fallback candidate if needed later. |

## 2. Processing Method ([engines/source_separation.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/source_separation.py))
- **Input Normalization:** Mono signals are duplicated to 2-channel stereo; audio is resampled to **`44,100 Hz`** (`HDEMUCS_HIGH_MUSDB_PLUS.sample_rate`).
- **Chunked Overlap-Add:** Processes `10.0 s` windows with `1.0 s` linear crossfade overlap, per-chunk mean/std normalization, and thread locking (`_SEP_LOCK`) to prevent concurrent OOM.
- **Generated Stems:** `vocals`, `drums`, `bass`, `other`, plus summed `instrumental` (`drums + bass + other`), saved as isolated per-session `PCM_16` WAV files under `tmp/sessions/<session_id>/stems/<song_id>/`.
- **Memory Management:** Clears Phase 3 AST/CLAP cache prior to loading HDemucs; supports `unload_after=True` to release weights and run `gc.collect()` after separation.
- **Artifact Warning:** Every stem output explicitly warns that separated stems are neural estimates and may retain accompaniment bleed or spectral/phase artifacts.

## 3. Phase 4 Corrective Audit (Verified in Phase 5)
- **Exact Dependency Constraints:** `.venv` runs `torch==2.15.0` and `torchaudio==2.11.1` (`Requires-Dist: torch>=2.11`). On Linux CPU environments, standard PyPI `torch` wheels declare CUDA package dependencies, so reproducible CPU-only Linux installs must specify `--extra-index-url https://download.pytorch.org/whl/cpu`.
- **Framework vs. Weight Licensing:** `torchaudio` wrapper code is **BSD-2-Clause**, whereas `HDEMUCS_HIGH_MUSDB_PLUS` weights originate from Meta Hybrid Demucs trained on MUSDB-HQ + extra tracks and carry separate model-weight/dataset terms that must be reviewed independently before commercial use.
- **Proportional Stem Scaling:** Updated `save_stem_wav` / peak-protection logic in [engines/source_separation.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/source_separation.py) to apply proportional scaling (`s_float * (0.999 / max_abs)`) whenever a stem peak exceeds `0.999` instead of hard-clipping, preserving relative waveform dynamics without overflow.
- **Session Cleanup & Memory:** Verified `SessionStorageManager.delete_song_stems` removes generated WAV stems when deleting a song or session, and `_SEP_LOCK` serializes heavy inference while purging Phase 3 AST/CLAP caches before HDemucs execution.
