"""Phase 6 Local Multilingual Translation Engine (CTranslate2 int8 NLLB-200).

Supports direct (zero-pivot) translation across English ('en'), Hindi ('hi'), and Gujarati ('gu'),
as well as other Whisper-detected NLLB-200 languages, preserving segment timestamps and
keeping original transcripts untouched.
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Any, Optional

from core.schemas import (
    FutureModuleResult,
    LyricsTranscriptionResult,
    LyricsTranslationResult,
    ModuleStatus,
    TranslatedSegmentItem,
)
from engines.language_detection import _classify_text_segment
from engines.model_manager import clear_model_cache, register_cache_cleaner

ISO_TO_NLLB: dict[str, str] = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "gu": "guj_Gujr",
    "mr": "mar_Deva",
    "pa": "pan_Guru",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "ur": "urd_Arab",
    "ne": "npi_Deva",
    "sa": "san_Deva",
    "ar": "arb_Arab",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "ru": "rus_Cyrl",
    "ja": "jpn_Jpan",
    "zh": "zho_Hans",
    "ko": "kor_Hang",
}

SUPPORTED_TRANSLATION_TARGETS: tuple[str, ...] = ("en", "hi", "gu")

_TRANS_LOCK = threading.Lock()
_LOADED_TRANS: dict[str, tuple[Any, Any]] = {}


def clear_translation_cache() -> None:
    """Release cached CT2 NLLB-200 translator cleanly."""
    with _TRANS_LOCK:
        _LOADED_TRANS.clear()
    gc.collect()


register_cache_cleaner("translation", clear_translation_cache)


def _get_translator(
    model_id: str = "JustFrederik/nllb-200-distilled-600M-ct2-int8",
    local_files_only: bool = False,
) -> tuple[Any, Any, float]:
    with _TRANS_LOCK:
        if model_id in _LOADED_TRANS:
            tr, tok = _LOADED_TRANS[model_id]
            return tr, tok, 0.0

        clear_model_cache(exclude_cleaner="translation")
        _LOADED_TRANS.clear()

        t0 = time.perf_counter()
        import ctranslate2
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        m_dir = snapshot_download(model_id, local_files_only=local_files_only)
        tr = ctranslate2.Translator(m_dir, device="cpu", compute_type="int8")
        tok = AutoTokenizer.from_pretrained(m_dir, local_files_only=True)
        _LOADED_TRANS[model_id] = (tr, tok)
        return tr, tok, round(time.perf_counter() - t0, 3)


def translate_lyrics(
    lyrics_res: Optional[LyricsTranscriptionResult],
    target_language: str = "en",
    source_language_override: str = "auto",
    model_id: str = "JustFrederik/nllb-200-distilled-600M-ct2-int8",
    local_files_only: bool = False,
    unload_after: bool = False,
    allow_noncommercial: bool = True,
    enabled: bool = True,
) -> LyricsTranslationResult:
    """Translate active (transcribed or user-corrected) segments preserving original text and timestamps."""
    tgt_iso = (target_language or "en").strip().lower()
    src_override = (source_language_override or "auto").strip().lower()

    base_limitations = [
        "Machine translation provides literal/contextual assistance and is NOT a verified literary or poetic interpretation.",
        "Translation uses NLLB-200 Distilled 600M (CTranslate2 int8, CC-BY-NC-4.0 strictly non-commercial); poetic idioms and mixed code-switching can degrade fluency.",
        "Alternative MIT-licensed AI4Bharat IndicTrans2 models require gated Hugging Face token approval upstream.",
    ]

    if not enabled:
        return LyricsTranslationResult(
            status=ModuleStatus.DISABLED,
            display_status="Not run (Disabled in profile)",
            model_name=model_id,
            source_language=src_override,
            target_language=tgt_iso,
            limitations=base_limitations,
        )

    if not allow_noncommercial and "nllb" in (model_id or "").lower():
        return LyricsTranslationResult(
            status=ModuleStatus.DISABLED,
            display_status="Disabled (Non-commercial model policy)",
            model_name=model_id,
            source_language=src_override,
            target_language=tgt_iso,
            limitations=base_limitations,
            unable_to_determine_reason="NLLB-200 carries a CC-BY-NC-4.0 (non-commercial) license and ALLOW_NONCOMMERCIAL_MODELS is false.",
        )

    if lyrics_res is None or not lyrics_res.active_segments:
        return LyricsTranslationResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="No lyrics available to translate",
            model_name=model_id,
            source_language=src_override,
            target_language=tgt_iso,
            limitations=base_limitations,
            unable_to_determine_reason="Transcribed or manually entered lyrics are required before translation.",
        )

    tgt_nllb = ISO_TO_NLLB.get(tgt_iso)
    if tgt_nllb is None:
        return LyricsTranslationResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status=f"Unsupported target language ({tgt_iso})",
            model_name=model_id,
            source_language=src_override,
            target_language=tgt_iso,
            limitations=base_limitations,
            unable_to_determine_reason=f"Target language '{tgt_iso}' is not mapped in NLLB-200 supported targets.",
        )

    t0 = time.perf_counter()
    seg_outputs: list[TranslatedSegmentItem] = []

    # Check if every segment is already in target language -> clean pass-through without loading heavy weights
    resolved_src_langs: list[str] = []
    for seg in lyrics_res.active_segments:
        if src_override != "auto":
            s_iso = src_override
        elif seg.language and seg.language not in {"auto", "unknown", ""}:
            s_iso = seg.language.lower()
        else:
            s_iso, _, _, _ = _classify_text_segment(seg.text, acoustic_hint=lyrics_res.detected_language)
        resolved_src_langs.append(s_iso)

    if all(s == tgt_iso for s in resolved_src_langs):
        for seg, s_iso in zip(lyrics_res.active_segments, resolved_src_langs):
            seg_outputs.append(
                TranslatedSegmentItem(
                    segment_id=seg.segment_id,
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                    source_language=s_iso,
                    target_language=tgt_iso,
                    source_text=seg.text,
                    translated_text=seg.text,
                    used_pivot=False,
                )
            )
        return LyricsTranslationResult(
            status=ModuleStatus.COMPLETED,
            display_status=f"Source matches target ({tgt_iso.upper()})",
            model_name=model_id,
            source_language=tgt_iso,
            target_language=tgt_iso,
            translated_full_text="\n".join(s.translated_text for s in seg_outputs),
            segments=seg_outputs,
            limitations=base_limitations,
            inference_time_sec=round(time.perf_counter() - t0, 3),
        )

    try:
        translator, tokenizer, _load_sec = _get_translator(model_id=model_id, local_files_only=local_files_only)
    except Exception as exc:
        return LyricsTranslationResult(
            status=ModuleStatus.FAILED,
            display_status="Translation model unavailable",
            model_name=model_id,
            source_language=src_override,
            target_language=tgt_iso,
            limitations=base_limitations,
            unable_to_determine_reason=f"Translation model failed to load ({exc}).",
        )

    try:
        for seg, s_iso in zip(lyrics_res.active_segments, resolved_src_langs):
            txt = (seg.text or "").strip()
            if not txt:
                continue
            if s_iso == tgt_iso:
                seg_outputs.append(
                    TranslatedSegmentItem(
                        segment_id=seg.segment_id,
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                        source_language=s_iso,
                        target_language=tgt_iso,
                        source_text=txt,
                        translated_text=txt,
                        used_pivot=False,
                    )
                )
                continue

            # For mixed or Latinized Hindi/Gujarati where script differs from s_iso, refine per-segment source hint
            seg_guess, _, _, _ = _classify_text_segment(txt, acoustic_hint=s_iso)
            eff_src = s_iso if src_override != "auto" else (seg_guess if seg_guess in ISO_TO_NLLB else s_iso)
            src_nllb = ISO_TO_NLLB.get(eff_src, "eng_Latn")

            tokenizer.src_lang = src_nllb
            src_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(txt))
            out_batch = translator.translate_batch(
                [src_tokens],
                target_prefix=[[tgt_nllb]],
                beam_size=3,
                max_decoding_length=160,
            )
            hyp = out_batch[0].hypotheses[0] if out_batch and out_batch[0].hypotheses else []
            if hyp and hyp[0] == tgt_nllb:
                hyp = hyp[1:]
            trans_txt = tokenizer.decode(tokenizer.convert_tokens_to_ids(hyp), skip_special_tokens=True).strip()

            seg_outputs.append(
                TranslatedSegmentItem(
                    segment_id=seg.segment_id,
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                    source_language=eff_src,
                    target_language=tgt_iso,
                    source_text=txt,
                    translated_text=trans_txt,
                    used_pivot=False,
                )
            )
    except Exception as exc:
        return LyricsTranslationResult(
            status=ModuleStatus.FAILED,
            display_status="Translation failed",
            model_name=model_id,
            source_language=src_override,
            target_language=tgt_iso,
            limitations=base_limitations,
            unable_to_determine_reason=f"Translation error: {exc}",
        )
    finally:
        if unload_after:
            clear_translation_cache()

    dom_src = resolved_src_langs[0] if resolved_src_langs else src_override
    return LyricsTranslationResult(
        status=ModuleStatus.COMPLETED,
        display_status=f"{dom_src.upper()} → {tgt_iso.upper()} (Direct CT2 NLLB-200)",
        model_name=model_id,
        model_version="ct2-int8",
        source_language=dom_src,
        target_language=tgt_iso,
        used_pivot=False,
        is_stale=False,
        translated_full_text="\n".join(s.translated_text for s in seg_outputs),
        segments=seg_outputs,
        limitations=base_limitations,
        inference_time_sec=round(time.perf_counter() - t0, 3),
    )


def run_translation(*_args, **_kwargs) -> FutureModuleResult:
    """Legacy Phase 1-5 stub wrapper."""
    return FutureModuleResult(
        module_name="translation",
        status=ModuleStatus.NOT_CONFIGURED,
        display_status="Use translate_lyrics()",
    )
