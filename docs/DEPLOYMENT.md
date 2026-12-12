# Deployment & Cloud Compatibility Guide (Phase 1–10)

## Execution Modes (`APP_MODE`)
1. **`standalone` (Default Public & Streamlit Cloud Mode):** Runs Streamlit purely with isolated per-session temporary files; zero PostgreSQL, Redis, Celery, Docker, or Flask required.
2. **`full_platform` (Optional Local/Server Mode — Flask + PostgreSQL + Redis + Celery + Streamlit):** Fails closed if `/api/v1/ready` cannot reach PostgreSQL or Redis. Never falls back silently to unauthenticated standalone mode.

## Public Streamlit Community Cloud Configuration
- **Repository:** GitHub (`dakshjoshi10/audio-pattern-detection`, branch `main`)
- **Main file path:** `app.py`
- **Python version (`3.11` Recommended Manually):** Select **Advanced settings -> Python version -> `3.11`** when creating the Streamlit Cloud app. Do **not** rely on `runtime.txt` or `.python-version`.
- **Core dependencies (`requirements.txt`):** Lightweight CPU signal-processing, visualization, localization, Raag reference matching, wellness catalog lookup, PDF (`WeasyPrint`), and Excel (`OpenPyXL`) stack (`75` resolved packages with `langid`/`pyloudnorm`; `pytest` excluded). Enforces `--only-binary` per-package directives for `numpy`, `scipy`, `numba`, `llvmlite`, `pandas`, `scikit-learn`, and `pyarrow` (compatible with both `pip` and `uv`, while keeping pure-Python `langid` and `pyloudnorm` sdists allowed). Widened upper bounds (`numpy>=1.26.4,<2.5.0`, `scipy>=1.11.0,<1.18.0`) provide precompiled `x86_64-manylinux_2_28` binary wheels on **both** Python `3.11` (`cp311`) and Python `3.14` (`cp314`) so NumPy never falls back to `.tar.gz` source builds.
- **System packages (`packages.txt`):** `ffmpeg`, `libsndfile1`, `libpango-1.0-0`, `libpangoft2-1.0-0`, `libharfbuzz0b`, `fonts-noto-core`, `fonts-deva`, `fonts-gujr` (`libcairo2` and `libgdk-pixbuf-2.0-0` omitted as WeasyPrint >= 63 uses `pydyf` + `Pillow` + Pango/HarfBuzz directly).
- **Optional Full Local AI (`requirements-advanced.txt`) & Backend (`requirements-backend.txt`):** Used on local Apple Silicon / Linux servers (`EXECUTION_PROFILE=local_advanced`) where neural models (AST, CLAP, Hybrid Demucs, Faster-Whisper, NLLB-200, XLM-RoBERTa) and Postgres/Redis/Celery run locally.
- **Graceful Degradation:** When optional neural packages (`torch`, `torchaudio`, `transformers`, `faster-whisper`, `ctranslate2`) are absent in lightweight cloud environments, DSP analysis, rhythm, pitch, audio quality, tonic/Swara estimation, 40-Raag DTW reference matching, manual lyrics analysis, wellness intelligence, and PDF/Excel/JSON/CSV exports operate normally while neural modules report `"Model unavailable"` cleanly.

## Execution Profiles

| Setting | Lightweight Cloud Profile (`cloud_lightweight`) | Advanced Local/Server Profile (`local_advanced`) |
| --- | --- | --- |
| Phase 3 AI | `MIT/ast-finetuned-audioset-10-10-0.4593` when neural deps installed; graceful unavailable state on minimal cloud `requirements.txt` | `MIT/ast-finetuned-audioset-10-10-0.4593` + `laion/clap-htsat-unfused` |
| Phase 4 Source Separation | **Disabled by default** (full-mix vocal fallback) | **Opt-in** (`HDEMUCS_HIGH_MUSDB_PLUS`, 10s chunks, 1s overlap) |
| Phase 5 Raag Intelligence | **Enabled (Lightweight DSP + 40-Raag Reference Engine)**, HPSS/pYIN + sliding window (`20s` win / `10s` hop) | Enabled with Phase 4 stem reuse when vocals separated, longer context windows |
| Phase 6 Lyrics, MT & NLP | **Disabled by default** during upload to conserve RAM; manual lyrics & theme/subtitle workflows always available | Enabled (`faster-whisper-small` ~1.64 GB peak RSS + on-demand CT2 NLLB-200 ~1.62 GB + XLM-R Sentiment ~1.13 GB, sequential cache eviction) |
| Phase 7 Wellness Intelligence | **Enabled** (`~0.26 ms`, `+0.2 MB` RSS; zero downloads; local JSON research lookup) | **Enabled** (`~0.26 ms`, `+0.2 MB` RSS; enriches context scores with Phase 3–6 outputs) |
| Device | CPU | Auto (`mps` on Apple Silicon / `cpu` fallback for PyTorch models; `int8` CPU for CT2 ASR/MT) |
| Peak RSS Observed | `~657 MB` (macOS minimal `requirements.txt` Streamlit 13-page E2E) / `~476 MB` (DSP + Wellness) / `~1.17 GB` (with AST) | `~2.00 GB` (AST+CLAP) / `~2.15 GB` (HDemucs 60s) / `~1.92 GB` (Sequential AST→Whisper→NLLB→XLM-R) |

## Cloud Compatibility Assessment
- Verified on **macOS Apple Silicon (ARM64, Python 3.11.15)** on both CPU and host MPS.
- **Not yet tested in a live Linux Streamlit Community Cloud container.**
- Reproducible Linux CPU-only installation (avoiding PyPI CUDA wheel pulls for `torch==2.15.0` / `torchaudio==2.11.1`):
  `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`
- Free ~1 GB RAM cloud containers cannot safely run `HDEMUCS_HIGH_MUSDB_PLUS` (~2.15 GB peak RSS), `faster-whisper-small` (~1.64 GB peak RSS), `NLLB-200` (~1.62 GB peak RSS), or `XLM-RoBERTa Sentiment` (~1.13 GB peak RSS). Keep heavy Phase 4/6 engines disabled by default in `cloud_lightweight` or deploy on `>=4 GB RAM` Linux instances. Note `NLLB-200` (`CC-BY-NC-4.0`) restricts usage to non-commercial research/educational contexts unless replaced.

## Local Run Commands (`full_platform` Mode)
See [LOCAL_SETUP.md](LOCAL_SETUP.md) and [DOCKER_SETUP.md](DOCKER_SETUP.md) for PostgreSQL, Redis, Celery (`--concurrency=1`), Flask (`127.0.0.1:5001`), and Streamlit (`http://localhost:8501`) orchestration.
```bash
# Standalone demo mode:
source .venv/bin/activate
streamlit run app.py --server.port 8501 --server.address localhost
```
