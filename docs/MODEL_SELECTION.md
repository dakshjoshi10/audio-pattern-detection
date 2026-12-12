# Phase 3 Model Research & Selection

## 1. Selection Criteria
Models were evaluated against Phase 3 requirements:
- Python 3.11, macOS Apple Silicon (ARM64), and Linux CPU compatibility without mandatory CUDA.
- Permissive open-source licenses with documented model/dataset terms.
- Native or verifiable label coverage for Mood, Genre, Instruments, and Audio Embeddings.
- Practical download footprint, warm load speed, and CPU memory overhead.

## 2. Candidate Evaluation Matrix

| Candidate | Architecture / Runtime | License | Weight Size (Disk) | Python 3.11 / ARM64 / Linux CPU | Verdict & Reasoning |
| --- | --- | --- | --- | --- | --- |
| **`MIT/ast-finetuned-audioset-10-10-0.4593`** | Audio Spectrogram Transformer (`transformers`, `safetensors`) | **BSD-3-Clause** | **330.38 MiB** | Yes (PyTorch + Hugging Face `transformers`) | **SELECTED (Primary Cloud & Local Model).** Cleanest supervised AudioSet 527-class coverage (10 target genres, Tabla/Sitar + 9 Western instruments + instrument families, 7 mood tags) plus 768-dim CLS embeddings. |
| **`laion/clap-htsat-unfused`** | HTSAT Audio + RoBERTa Text (`transformers`) | **Apache-2.0** | **1,175.24 MiB** (both `bin` & `safetensors` cached; ~615 MB single weight file) | Yes (PyTorch + Hugging Face `transformers`) | **SELECTED (Optional Advanced Local Profile).** Provides 512-dim joint audio-text embeddings for cosine similarity and zero-shot scoring across all 12 mood labels with a non-musical rejection prompt. Excluded from Cloud Lightweight Profile to conserve memory/disk. |
| **PANNs (`panns_inference` / Cnn14)** | CNN14 (`torch`) | MIT code / research weights | ~327 MB | Conditional (defaults to `cuda`; requires custom device patching) | **Not selected.** Covers the same AudioSet 527 ontology as MIT AST, but `panns_inference` is less cleanly maintained than Hugging Face `transformers` `safetensors`. |
| **YAMNet (`tensorflow-hub`)** | MobileNetV1 (`tensorflow`) | Apache-2.0 | ~15–20 MB model + ~600 MB TF wheel | Requires TensorFlow 2.x stack | **Not selected.** Adding TensorFlow alongside PyTorch bloats environment size and memory; lacks 768/512-dim joint music-text embeddings. |
| **MusicNN (`musicnn`)** | CNN (`tensorflow`/`keras`) | ISC | Lightweight | **Legacy TF/Keras conflicts on Python 3.11** | **Rejected.** Slower upstream maintenance and dependency conflicts on Python 3.11 + ARM64. |

## 3. Two-Profile Deployment Architecture
- **Lightweight Cloud Profile (`cloud_lightweight`, default):** Loads **only `MIT/ast-finetuned-audioset-10-10-0.4593`** on CPU (`10s` segments, max `6` chunks sequentially), producing Genre, Instrument, supported Mood subset (7 labels), Heuristic Recommendations, and 768-dim AST + 34-dim Acoustic Baseline embeddings.
- **Advanced Local/Server Profile (`local_advanced`):** Adds **`laion/clap-htsat-unfused`** (`5s` segments, max `18` chunks) for all 12 zero-shot mood labels and 512-dim joint audio-text CLAP embeddings.
