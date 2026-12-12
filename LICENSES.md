# Software, Model & Dataset Licenses

> **Compliance Rule:** Every dependency, pretrained model, and dataset must be reviewed for license compatibility and attribution requirements prior to integration or commercial distribution.

## Phase 1–5 Installed Dependencies

| Package / Tool | Purpose | License (Review upstream before commercial use) | Notes |
| --- | --- | --- | --- |
| Python 3.11 | Runtime | PSF License | Installed via `uv` in isolated `.venv` |
| Streamlit | Frontend dashboard | Apache-2.0 | Local/cloud UI |
| Librosa | Audio MIR & DSP | ISC License | Phase 1–5 DSP, HPSS & `pYIN` |
| NumPy / SciPy / Pandas | Numerical, DSP, CSV | BSD-3-Clause | Apple Silicon & Linux CPU compatible |
| scikit-learn / joblib | Phase 5 ML baseline training scripts & evaluation | BSD-3-Clause | Supervised training pipeline in `training/` |
| SoundFile | WAV/FLAC I/O | BSD-3-Clause | Wraps `libsndfile` (LGPL-2.1) |
| PyLoudNorm | ITU-R BS.1770-4 LUFS | MIT License | Loudness measurement |
| Plotly | Interactive visualizations | MIT License | Dark-theme charts |
| Pydantic | Result & config schemas | MIT License | Strict output contracts |
| PyTorch (`torch==2.15.0`) | CPU/MPS tensor inference | BSD-3-Clause | No CUDA on macOS; Linux CPU deployments must pass `--extra-index-url https://download.pytorch.org/whl/cpu` |
| TorchAudio (`torchaudio==2.11.1`) | Hybrid Demucs pipeline | **BSD-2-Clause** (framework code) | Official PyTorch audio library (`Requires-Dist: torch>=2.11`) |
| Transformers (`transformers==5.27.1`) | Pretrained AST & CLAP loading | Apache-2.0 | Hugging Face model wrappers |
| Safetensors | Safe tensor serialization | Apache-2.0 | Zero-pickle model loading |
| psutil (`psutil==7.2.2`) | Process RSS memory telemetry | BSD-3-Clause | Performance benchmarking |
| Pytest (`pytest==8.4.2`) | Automated testing | MIT License | Synthetic & E2E verification |
| Faster-Whisper (`faster-whisper==1.2.1`, `ctranslate2==4.9.2`, `onnxruntime==1.32.0`) | Phase 6 CPU `int8` multilingual ASR | MIT License | Zero PyTorch conflict; `av==18.1.1` (`BSD-3-Clause`, wraps LGPL FFmpeg) |
| SentencePiece (`sentencepiece==0.2.3`) | NLLB-200 tokenization | Apache-2.0 | Standard Google tokenizer |
| langid (`langid==1.1.6`) | Statistical n-gram text LID | BSD-2-Clause | Lightweight script-agnostic text LID |
| FFmpeg / FFprobe | MP3/M4A decoding & probing | LGPL / GPL (depends on Homebrew build flags) | Verify codec flags before commercial redistribution |
| Flask (`3.1.3`) & Flask-CORS (`5.0.1`) | Phase 8 REST API (`/api/v1/*`) | **BSD-3-Clause** / **MIT** | Full-platform HTTP layer |
| SQLAlchemy (`2.0.59`), Alembic (`1.20.1`), `psycopg2-binary` (`2.9.13`) | PostgreSQL ORM & schema migrations | **MIT** / **LGPL-3.0-with-linking-exception** | Dedicated project DB & isolated test DB |
| Celery (`5.7.0`), `redis-py` (`5.3.1`), Redis (`8.12.2`) | Background queue, broker & login rate limiter | **BSD-3-Clause** / **MIT** / **RSALv2 / SSPLv1 (Redis 8)** | Review Redis 8 source-available dual-license before managed commercial hosting |
| `argon2-cffi` (`23.1.0`), `PyJWT` (`2.15.1`), `requests` (`2.33+`) | Argon2id password hashing, JWT access tokens, API client | **MIT** / **Apache-2.0** | Zero plaintext password or secret storage |
| WeasyPrint (`70.0`), OpenPyXL (`3.1.5`), PyPDFium2 (`5.15.2`), Pillow (`13.0.0`) | HarfBuzz Indic PDF reports, macro-free XLSX workbooks, PDF page verification | **BSD-3-Clause** / **MIT** / **Apache-2.0** / **HPND** | Uses system Pango/HarfBuzz/Cairo (LGPL/MIT) without AGPLv3 |

## Phase 3–6 Active Pretrained Models & Knowledge Bases

| Model ID / Asset | Purpose | Code / Weight License | Dataset / Upstream Notes |
| --- | --- | --- | --- |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | Genre, Instrument, AudioSet Mood subset, 768-d embeddings | **BSD-3-Clause** | Fine-tuned on AudioSet (CC-BY-4.0) |
| `laion/clap-htsat-unfused` | Zero-shot 12-label Mood & 512-d embeddings (Advanced Profile) | **Apache-2.0** | Trained on LAION-Audio-630K + AudioSet |
| `torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS` | 4-stem source separation (`vocals`, `drums`, `bass`, `other`) | **BSD-2-Clause** (`torchaudio` code); **Model weights are governed by Meta Hybrid Demucs / MUSDB-HQ terms — NOT BSD-2-Clause** | Verify commercial weight & training-dataset terms before any commercial redistribution |
| `Systran/faster-whisper-small` & `base` (`int8`) | Phase 6 multilingual ASR (`small`: 461.1 MiB; `base`: 138.5 MiB) | **MIT License** | CTranslate2 conversions of OpenAI Whisper |
| `ukta-app/whisper-gujarati-ct2` (`int8`) | Optional Gujarati-script specialized ASR (`241.3 MiB`) | **Apache-2.0** | Fine-tuned on Gujarati ASR audio; emits native Gujarati script |
| `JustFrederik/nllb-200-distilled-600M-ct2-int8` | Phase 6 direct 6-direction EN↔HI↔GU translation (`593.8 MiB`) | **CC-BY-NC-4.0 (Strictly Non-Commercial)** | Research/educational use only; runtime toggle `ALLOW_NONCOMMERCIAL_MODELS=false` cleanly disables NLLB-200 (`Status: Disabled`); replace with MIT/Apache MT for commercial distribution |
| `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` | Phase 6 multilingual lyrical sentiment (`1,060.7 MiB`) | **Verify upstream HF repository license before commercial use** (`license` tag omitted in HF metadata; trained on `tweet_sentiment_multilingual`) | Direct EN/HI polarity + experimental zero-shot XLM-R transfer on GU |
| Phase 5 Reference Catalogue ([data/raag_references/raag_catalog.json](file:///Users/dakshjoshi/Desktop/PROJECT-2/data/raag_references/raag_catalog.json)) | 40-entry Hindustani & Carnatic musicological reference index | Project repository reference metadata | Curated from standard musicological texts; **not** third-party redistribution of audio |
| Phase 7 Curated Research Catalog ([data/wellness_research/research_catalog.json](file:///Users/dakshjoshi/Desktop/PROJECT-2/data/wellness_research/research_catalog.json)) | 18 DOI/PMID-verified citation summaries & Level C cultural notes | Original project bibliographic metadata (`PMID`/`DOI` indexed) | Stores structured citations and concise original summaries only; **no** copyrighted full-text papers copied |

## Phase 5 Researched & Rejected / Uninstalled Dependencies & Datasets

| Candidate | Target Phase | License / Access Status | Reason Excluded in Phase 5 |
| --- | --- | --- | --- |
| `facebookresearch/demucs` | Replaced in Phase 4 | MIT, **archived 1 Jan 2025** | Replaced by `torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS` |
| `essentia` / `compiam` | Phase 5 | **AGPL-3.0-or-later** (commercial license required) | Excluded to avoid copyleft AGPLv3 contamination; equivalent DSP/salience tonic & contour algorithms implemented natively with BSD/ISC libraries |
| Saraga v1.5 (`mirdata`) | Phase 5 | **CC BY-NC-SA 4.0** (non-commercial) | ~18.5 GB total (`14.4 GB` Carnatic + `4.1 GB` Hindustani); exceeds 2 GB Phase 5 download guardrail |
| CompMusic IAM Raga Audio (`zenodo.7278510`) | Phase 5 | Restricted access on Zenodo | Audio requires explicit request/approval; metadata (`zenodo.7278505` = `3,445.15 MiB` indivisible zip, CC-BY-4.0) inspected via API only |
| `facebook/m2m100_418M` & `lxyuan/distilbert-*` | Phase 6 (Rejected) | MIT / Apache-2.0 | Audited and rejected after Gujarati translation hallucinations (`m2m100`) and negative-sentiment bias (`distilbert`) |
| `ai4bharat/indictrans2-*` | Phase 6 (Gated) | MIT | `401 Unauthorized` gated repo on Hugging Face |
| OpenSLR SLR78 (`1rsh/gujarati-f-openslr`) | Phase 6 validation only | CC BY-SA 4.0 | Used strictly 3 transient test WAV clips in `tmp/eval_samples/` (`<2 MB`), excluded from Git |
