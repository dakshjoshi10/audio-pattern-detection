# Phase 3–8 Performance & Memory Benchmarks

All measurements below were recorded directly on **macOS Apple Silicon (ARM64)** running **Python 3.11.15** in `.venv`.

## 1. Model Disk Footprint & Load Latency

| Model / Asset | Weight Files on Disk | Cold-Disk Load Time | Warm / Cached Load Time |
| --- | --- | --- | --- |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | **330.38 MiB** (`model.safetensors`) | **1.014 s** (initial download: 73.45 s) | **0.07 s** (HF cache) / **0.00 s** (process singleton) |
| `laion/clap-htsat-unfused` | **1,175.24 MiB** (`pytorch_model.bin` + `model.safetensors`) | **0.137 s** (warm HF cache) | **0.00 s** (process singleton) |
| `torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS` | **319.19 MiB** (`334,697,255` bytes, `hdemucs_high_trained.pt`) | **0.199 s** (warm torch cache; initial download + load: 39.49 s) | **0.00 s** (process singleton) |
| Phase 5 Curated 40-Raag Reference Catalog (`raag_catalog.json`) | **< 100 KB** JSON metadata | **< 0.01 s** (`lru_cache` singleton) | **0.00 s** |
| `Systran/faster-whisper-base` (`int8`) | **138.5 MiB** (`~282 MB` HF cache) | **27.55 s** (incl. download) | **0.00 s** (process singleton) |
| `Systran/faster-whisper-small` (`int8`) | **461.1 MiB** (`~927 MB` HF cache) | **61.60 s** (incl. download) | **0.00 s** (process singleton) |
| `ukta-app/whisper-gujarati-ct2` (`int8`) | **241.3 MiB** | **40.22 s** (incl. download) | **0.00 s** (process singleton) |
| `JustFrederik/nllb-200-distilled-600M-ct2-int8` | **593.8 MiB** `model.bin` | **81.76 s** (incl. download) | **0.00 s** (process singleton) |
| `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` | **1,060.7 MiB** `pytorch_model.bin` | **130.42 s** (incl. download) | **0.00 s** (process singleton) |

## 2. Processing Speed and Peak RSS Memory

| Workload | Device | Inference / Total Time | Peak RSS Memory (`ru_maxrss` / `psutil`) |
| --- | --- | --- | --- |
| Phase 1–2 DSP only (30s track) | CPU | ~3.8 s | **475.55 MB** |
| Phase 3 `cloud_lightweight` (30s track, AST 3× 10s) | CPU | **5.56 s** total (`0.715 s` AST inference) | **1,168.42 MB** |
| Phase 3 `local_advanced` (30s track, AST + CLAP) | CPU | **4.47 s** (warm AST, `1.387 s` AST + `0.271 s` CLAP) | **2,000.64 MB** |
| Phase 4 HDemucs 4-Stem Separation (30s stereo 44.1 kHz) | CPU | **3.45 s** | **2,072.7 MB** (`ru_maxrss` peak) |
| Phase 4 HDemucs 4-Stem Separation (60s stereo 44.1 kHz) | CPU | **6.59 s** | **2,148.7 MB** (`ru_maxrss` peak) |
| Phase 4 HDemucs 5s Smoke Check | MPS (Apple Silicon) | **3.932 s** (includes first Metal kernel compilation) | Verified functional on host macOS; auto-falls back to CPU when MPS unavailable |
| Phase 5 Standalone Raag Intelligence (30s audio) | CPU | **6.361 s** | **661.55 MB** (`ru_maxrss` peak; `383.84 MB` pre-call) |
| Phase 5 Standalone Raag Intelligence (60s audio) | CPU | **12.563 s** | **808.42 MB** (`ru_maxrss` peak; `419.17 MB` pre-call) |
| **Phase 6 Faster-Whisper `base` (30s / 60s audio)** | **CPU (`int8`)** | **4.639 s (30s)** / **8.216 s (60s)** | **817.61 MB (30s)** / **809.70 MB (60s)** (`~48 MB` pre-call) |
| **Phase 6 Faster-Whisper `small` (30s / 60s audio)** | **CPU (`int8`)** | **10.894 s (30s)** / **12.574 s (60s)** | **1,630.70 MB (30s)** / **1,644.41 MB (60s)** (`~48 MB` pre-call) |
| **Phase 6 CT2 NLLB-200 Direct Translation (2 lines, EN/HI→GU)** | **CPU (`int8`)** | **3.399 s** (cold-from-disk load + infer) | **1,617.94 MB** (`ru_maxrss` peak) |
| **Phase 6 XLM-RoBERTa Lyrical Sentiment (2 lines, EN/HI)** | **CPU** | **3.086 s** (cold-from-disk load + infer) | **1,134.61 MB** (`ru_maxrss` peak) |
| **Phase 7 Wellness Engine + 5-Track Library Ranking** | **CPU** | **0.26 ms** (`analyze_wellness`) + **0.14 ms** (`recommend_from_library`) | **45.5 MB** total (**+0.2 MB** incremental RSS over `45.3 MB` pre-call) |

## 3. Single-Process Sequential Eviction Audit (Phase 7 Model Memory Verification)
Measured sequentially inside **one Python 3.11.15 process** (`Baseline = 45.1 MB`) using coordinated `clear_model_cache()` eviction between steps:

| Sequential Stage | Stage Duration | Post-Stage RSS (`psutil`) | After `clear_model_cache()` RSS | Cumulative Process Peak (`ru_maxrss`) |
| --- | --- | --- | --- | --- |
| 1. `AST AudioSet` | `1.74 s` | `805.2 MB` | `474.8 MB` (`-330.4 MB` released) | `805.2 MB` |
| 2. `Faster-Whisper base (int8)` | `1.68 s` | `1,080.0 MB` | `1,079.9 MB` (CT2 arena retained) | `1,080.0 MB` |
| 3. `NLLB-200 CT2 int8` | `1.72 s` | `1,917.3 MB` | `1,323.2 MB` (`-594.1 MB` released) | **`1,917.3 MB`** |
| 4. `XLM-RoBERTa Sentiment` | `1.53 s` | `1,339.4 MB` | `949.5 MB` (`-389.9 MB` released) | **`1,917.3 MB`** |

> **Audit Finding (Phase 7 Corrective Audit):** `clear_model_cache()` releases PyTorch/Transformers weight buffers (`330–594 MB` steps measured on macOS), recording a measured single-process sequential cumulative peak of **`1,917.3 MB`** across AST -> Whisper `base` -> NLLB-200 -> XLM-RoBERTa (simultaneous multi-model residency was NOT benchmarked directly). Because CTranslate2 (`Whisper` / `NLLB`) retains native allocator pools in-process, Phase 8 delegates heavy AI stages in Celery to short-lived child processes (`WORKER_ISOLATE_HEAVY_MODELS=true`) so OS pages return cleanly upon task completion.

## 4. Phase 8 Live Full-Platform Benchmarks & System RSS (`macOS ARM64`)
Measured during live E2E execution against `127.0.0.1:5432` PostgreSQL 16, `127.0.0.1:6379` Redis 8.12.2, Flask 3.1.3 (`:5001`), Celery 5.7.0 (`concurrency=1`), and Streamlit (`:8501`):

- **Register + Argon2id Login:** `181.8 ms`
- **Authorized Audio Upload + Validation + Private Storage Save + PG Insert:** `76.4 ms`
- **Async Background Celery Analysis (`4s` stereo WAV, DSP + AST + Raag + Wellness):** `5.12 s` end-to-end
- **WeasyPrint HarfBuzz Indic PDF Export (`3 pages`, Hindi + English + charts):** `623.1 ms` (`113,708 bytes`)
- **OpenPyXL 10-Sheet Excel Export:** `34.9 ms` (`19,127 bytes`)
- **Live Stack Resident Memory (`psutil` RSS snapshot):** PostgreSQL backend cluster `~71.8 MB`, Redis `9.6 MB`, Streamlit UI `36.2 MB`, Flask API `412.6 MB`, Celery Worker `314.6 MB` (`~844.8 MB` combined baseline across services prior to heavy neural workloads).

## 5. Cloud Deployment Implications
- **Coordinated Eviction:** Because individual Phase 4/6 neural models reach `1.13–2.15 GB` peak RSS each, [engines/model_manager.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/model_manager.py) automatically clears conflicting cached weights whenever AST, CLAP, HDemucs, Whisper, NLLB-200, or XLM-RoBERTa loads sequentially.
- **Free Tier (`~1 GB RAM`):** Keep HDemucs, Whisper `small`, NLLB-200, and XLM-RoBERTa disabled by default; even `faster-whisper-base` reaches `~818 MB` peak RSS alone, so full Phase 3–6 pipelines require `>= 4 GB RAM` Linux containers for comfortable margin.
