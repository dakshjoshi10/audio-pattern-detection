# Model Cards — Phase 3 Active Models

## Model Card 1: `MIT/ast-finetuned-audioset-10-10-0.4593`
- **Task:** Multi-label audio classification (Genre, Instruments, Instrument Families, AudioSet Mood subset) + 768-dim CLS embeddings.
- **Architecture:** Audio Spectrogram Transformer (`ASTForAudioClassification`), 86.6M parameters, 16 kHz input.
- **Source & License:** Hugging Face `MIT/ast-finetuned-audioset-10-10-0.4593` — **BSD-3-Clause** (trained on Google AudioSet, 527 classes).
- **Score Semantics:** Independent per-class **sigmoid outputs (`uncalibrated_audioset_sigmoid`)**. Scores are NOT calibrated probabilities.
- **Supported Genre Labels (10):** `Pop`, `Rock`, `Jazz`, `Blues`, `Classical`, `Bollywood` (`Music of Bollywood`), `Carnatic` (`Carnatic music`), `Hip-hop`, `EDM`, `Electronic`.
- **Unsupported Genre Labels (9):** `Hindustani`, `Indian folk`, `Gujarati folk`, `Devotional`, `Ghazal`, `Sufi`, `Rap`, `Instrumental`, `Fusion`.
- **Supported Instrument Labels (11):** Indian (`Tabla`, `Sitar`), Western (`Guitar`, `Piano`, `Violin`, `Drums`, `Bass`, `Keyboard`, `Synthesizer`, `Saxophone`, `Flute`), plus parent families (`Percussion`, `Plucked string`, `Bowed string`, `Wind / Woodwind`, `Brass`, `Keyboard`).
- **Unsupported Instrument Labels (9):** `Harmonium`, `Bansuri`, `Sarangi`, `Tanpura`, `Veena`, `Santoor`, `Dholak`, `Shehnai`, `Mridangam`.
- **Supported Mood Labels in AST-only Mode (7):** `Happy` (`Happy music`), `Sad` (`Sad music`), `Calm` (`Tender music`), `Energetic` (`Exciting music`), `Aggressive` (`Angry music`), `Mysterious` (`Scary music`), `Devotional` (`Chant`/`Mantra`).
- **Unsupported Mood Labels in AST-only Mode (5):** `Romantic`, `Peaceful`, `Motivational`, `Nostalgic`, `Reflective`.
- **Known Limitations:** AudioSet is a general YouTube sound-event dataset, not a curated Indian classical or Bollywood corpus; regional tags (`Carnatic`, `Bollywood`, `Tabla`, `Sitar`) have not yet been benchmarked on a held-out Indian music test set in this project.

## Model Card 2: `laion/clap-htsat-unfused`
- **Task:** Zero-shot acoustic mood scoring (all 12 target mood labels + non-musical rejection prompt) and 512-dim joint audio-text embeddings for cosine similarity.
- **Architecture:** HTSAT audio encoder + RoBERTa text encoder (`ClapModel`), 48 kHz input.
- **Source & License:** Hugging Face `laion/clap-htsat-unfused` — **Apache-2.0**.
- **Score Semantics:** Normalized audio-text cosine similarity passed through temperature-scaled softmax (`uncalibrated_zero_shot_softmax`) across 13 prompts. **NOT calibrated probabilities.**
- **Known Limitations:** Zero-shot prompts are not calibrated on multi-label emotion benchmarks; acoustic mood remains strictly separate from lyrical sentiment and vocal emotion. Larger disk/RAM footprint (~615 MB single weight format) makes it suitable for the Advanced Local Profile rather than constrained free cloud containers.
