"""Phase 6 Multilingual Lyrical Sentiment Analysis Engine.

Uses `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` (English & Hindi directly trained;
zero-shot XLM-R cross-lingual transfer for Gujarati with optional translated-text fallback).
Keeps lyrical sentiment completely isolated from acoustic mood, vocal emotion, and medical claims.
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Any, Optional

import numpy as np

from core.schemas import (
    LyricalSentimentResult,
    LyricsTranscriptionResult,
    LyricsTranslationResult,
    ModuleStatus,
    SegmentSentimentItem,
)
from engines.model_manager import clear_model_cache, register_cache_cleaner

_SENT_LOCK = threading.Lock()
_LOADED_SENT: dict[str, tuple[Any, Any]] = {}


def clear_sentiment_cache() -> None:
    """Release cached XLM-RoBERTa sentiment model cleanly."""
    with _SENT_LOCK:
        _LOADED_SENT.clear()
    gc.collect()


register_cache_cleaner("lyrical_sentiment", clear_sentiment_cache)


def _get_sentiment_model(
    model_id: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
    local_files_only: bool = False,
) -> tuple[Any, Any, float]:
    with _SENT_LOCK:
        if model_id in _LOADED_SENT:
            tok, mod = _LOADED_SENT[model_id]
            return tok, mod, 0.0

        clear_model_cache(exclude_cleaner="lyrical_sentiment")
        _LOADED_SENT.clear()

        t0 = time.perf_counter()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
        mod = AutoModelForSequenceClassification.from_pretrained(model_id, local_files_only=local_files_only)
        mod.eval()
        _LOADED_SENT[model_id] = (tok, mod)
        return tok, mod, round(time.perf_counter() - t0, 3)


def analyze_lyrical_sentiment(
    lyrics_res: Optional[LyricsTranscriptionResult],
    translation_res: Optional[LyricsTranslationResult] = None,
    model_id: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
    local_files_only: bool = False,
    unload_after: bool = False,
    enabled: bool = True,
) -> LyricalSentimentResult:
    """Classify per-segment and overall lyrical sentiment strictly separate from acoustic mood."""
    base_limitations = [
        "Lyrical sentiment reflects textual polarity of words only — NEVER infer the singer's or listener's personal mental health or lived emotion.",
        "XLM-RoBERTa multilingual sentiment is fine-tuned on 8 languages (including English and Hindi); Gujarati scores rely on experimental zero-shot cross-lingual transfer (unvalidated on a representative Gujarati lyric benchmark) or English translation fallback.",
        "Sarcasm, metaphor, devotional longing (viraha), and artistic ambiguity can cause polarity errors.",
    ]

    if not enabled:
        return LyricalSentimentResult(
            status=ModuleStatus.DISABLED,
            display_status="Not run (Disabled in profile)",
            model_name=model_id,
            limitations=base_limitations,
        )

    if lyrics_res is None or not lyrics_res.active_segments:
        return LyricalSentimentResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=model_id,
            limitations=base_limitations,
            unable_to_determine_reason="No lyrics available for sentiment analysis.",
        )

    valid_segs = [s for s in lyrics_res.active_segments if len((s.text or "").strip()) >= 3]
    if not valid_segs:
        return LyricalSentimentResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            model_name=model_id,
            limitations=base_limitations,
            unable_to_determine_reason="Transcript text is too short or non-lexical for sentiment evaluation.",
        )

    # Optional English translation map for fallback if requested/present
    trans_by_id: dict[int, str] = {}
    if translation_res and not translation_res.is_stale and translation_res.target_language == "en":
        for ts in translation_res.segments:
            trans_by_id[ts.segment_id] = ts.translated_text

    t0 = time.perf_counter()
    try:
        tok, mod, _ = _get_sentiment_model(model_id=model_id, local_files_only=local_files_only)
        import torch
    except Exception as exc:
        return LyricalSentimentResult(
            status=ModuleStatus.FAILED,
            display_status="Sentiment model unavailable",
            model_name=model_id,
            limitations=base_limitations,
            unable_to_determine_reason=f"Sentiment model failed to load ({exc}).",
        )

    seg_items: list[SegmentSentimentItem] = []
    used_fallback_any = False

    try:
        id2label = {int(k): str(v).lower() for k, v in mod.config.id2label.items()}
        for seg in valid_segs:
            text_to_eval = seg.text
            used_fb = False
            # If user explicitly translated Gujarati (or rare language) into English already and segment language is 'gu',
            # optionally prefer English translation only when original text has non-Gujarati ambiguity; actually evaluate original first,
            # and fall back to English translation only if original yields high neutral uncertainty > 0.70!
            inp = tok(text_to_eval, return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                probs = torch.softmax(mod(**inp).logits, dim=-1)[0].cpu().numpy()

            sc = {id2label[i]: round(float(probs[i]), 4) for i in range(len(probs))}
            if seg.language == "gu" and seg.segment_id in trans_by_id and sc.get("neutral", 0.0) > 0.70:
                inp_fb = tok(trans_by_id[seg.segment_id], return_tensors="pt", truncation=True, max_length=256)
                with torch.no_grad():
                    probs_fb = torch.softmax(mod(**inp_fb).logits, dim=-1)[0].cpu().numpy()
                sc = {id2label[i]: round(float(probs_fb[i]), 4) for i in range(len(probs_fb))}
                used_fb = True
                used_fallback_any = True

            pos = sc.get("positive", 0.0)
            neg = sc.get("negative", 0.0)
            neu = sc.get("neutral", 0.0)

            if pos >= 0.35 and neg >= 0.35:
                lbl = "Mixed"
            elif max(pos, neg, neu) < 0.40:
                lbl = "Unable to determine"
            else:
                top_k = max(("positive", "negative", "neutral"), key=lambda k: sc.get(k, 0.0))
                lbl = top_k.capitalize()

            seg_items.append(
                SegmentSentimentItem(
                    segment_id=seg.segment_id,
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                    text_preview=(seg.text[:75] + "...") if len(seg.text) > 78 else seg.text,
                    language=seg.language,
                    label=lbl,
                    scores=sc,
                    used_translation_fallback=used_fb,
                )
            )
    except Exception as exc:
        return LyricalSentimentResult(
            status=ModuleStatus.FAILED,
            display_status="Sentiment analysis failed",
            model_name=model_id,
            limitations=base_limitations,
            unable_to_determine_reason=f"Lyrical sentiment inference failed: {exc}",
        )
    finally:
        if unload_after:
            clear_sentiment_cache()

    mean_pos = round(float(np.mean([s.scores.get("positive", 0.0) for s in seg_items])), 4)
    mean_neg = round(float(np.mean([s.scores.get("negative", 0.0) for s in seg_items])), 4)
    mean_neu = round(float(np.mean([s.scores.get("neutral", 0.0) for s in seg_items])), 4)
    agg_scores = {"positive": mean_pos, "neutral": mean_neu, "negative": mean_neg}

    pos_segs = sum(1 for s in seg_items if s.label == "Positive")
    neg_segs = sum(1 for s in seg_items if s.label == "Negative")

    if (pos_segs >= 1 and neg_segs >= 1) or (mean_pos >= 0.32 and mean_neg >= 0.32) or any(s.label == "Mixed" for s in seg_items):
        overall = "Mixed"
    elif max(mean_pos, mean_neg, mean_neu) < 0.38:
        overall = "Unable to determine"
    else:
        overall = max(("positive", "neutral", "negative"), key=lambda k: agg_scores[k]).capitalize()

    return LyricalSentimentResult(
        status=ModuleStatus.COMPLETED if overall != "Unable to determine" else ModuleStatus.UNABLE_TO_DETERMINE,
        display_status=overall,
        model_name=model_id,
        overall_label=overall,
        polarity_scores=agg_scores,
        segments=seg_items,
        is_stale=bool(lyrics_res.stale_downstream),
        used_translation_fallback=used_fallback_any,
        limitations=base_limitations,
        inference_time_sec=round(time.perf_counter() - t0, 3),
    )
