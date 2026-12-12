# Multilingual Translation Model Evaluation

Implementation: [engines/translation.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/engines/translation.py)

## 1. Candidate Evaluation Across All 6 Directions (`en ↔ hi ↔ gu`)

| Candidate Model | Disk / Weight Footprint | License | Access / Deps | Empirical Test Outcome (`en/hi/gu`) | Verdict |
| --- | --- | --- | --- | --- | --- |
| **`JustFrederik/nllb-200-distilled-600M-ct2-int8`** | **`593.8 MiB` `model.bin`** (`~617 MiB` total w/ tokenizer) | **CC-BY-NC-4.0** (Non-commercial research) | Open HF repo; runs natively on installed `ctranslate2 int8` + `transformers` tokenizer | **All 6 direct pairs (`en↔hi`, `en↔gu`, `hi↔gu`) verified clean, coherent, zero English pivot** | **SELECTED** (disclosing CC-BY-NC-4.0 non-commercial license) |
| `facebook/m2m100_418M` | `1,846.1 MiB` (`pytorch_model.bin`) | MIT | Open HF repo | `en↔hi` clean, but **`en->gu` / `hi->gu` repetition collapse** & **`gu->en` Arabic hallucination** (`تيْحي...`) | **Rejected after empirical check** |
| `ai4bharat/indictrans2-{en-indic,indic-en}-dist-200M` | `1,047.5 MiB` + `871.0 MiB` (`+ 1.22 GiB` indic-indic) | MIT | **Gated repo (`401 Unauthorized` without HF access token)** + heavy `IndicTransToolkit` tree (`sphinx`, etc.) | Cannot access unauthenticated without explicit token/approval | **Not selected (Gated)** |
| `facebook/nllb-200-distilled-600M` (FP32 PyTorch) | `2,346.5 MiB` (`2.29 GiB`) | CC-BY-NC-4.0 | Exceeds 2 GB single-model threshold | Functional but larger RAM/disk vs CT2 int8 | Replaced by quantized CT2 int8 sibling |

## 2. Translation Properties & Limitations
- **Direct 6-Direction Coverage (`used_pivot = False`):** Translates directly between `eng_Latn`, `hin_Deva`, and `guj_Gujr` (plus 20+ additional Whisper languages mapped in `ISO_TO_NLLB`) without English pivot errors.
- **Provenance & Timestamps:** Operates over `active_segments` (capturing user corrections cleanly), preserves exact `start_sec` / `end_sec`, never mutates `machine_segments`, and clearly flags `is_stale=True` if lyrics are later edited.
- **Commercial Restriction & Policy Toggle (`ALLOW_NONCOMMERCIAL_MODELS`):** Because NLLB-200 weights carry **`CC-BY-NC-4.0`**, setting `ALLOW_NONCOMMERCIAL_MODELS=false` in `.env` cleanly disables `JustFrederik/nllb-200-distilled-600M-ct2-int8` (`Status: Disabled (Non-commercial model policy)`). Commercial redistribution requires switching to an Apache/MIT-licensed replacement (e.g., user-authorized IndicTrans2 after gated Hugging Face access approval).
- **Literary Caveat:** Machine translation provides literal/contextual meaning only and does not capture poetic meter, rhyme, or cultural double meanings.
