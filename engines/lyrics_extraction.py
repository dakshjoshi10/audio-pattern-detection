"""Phase 6 Multilingual Lyrics Transcription, Hallucination Rejection & Manual Editing Engine.

Uses faster-whisper (CTranslate2 int8 CPU) for timestamped English, Hindi, Gujarati, and
general multilingual transcription, with strict silence/instrumental gates, intra-segment
hallucination rejection that preserves legitimate repeated choruses, and separate storage
for machine-generated vs. user-corrected lyrics.
"""

from __future__ import annotations

import gc
import re
import threading
import time
import unicodedata
import warnings
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Optional

import librosa
import numpy as np

from core.schemas import (
    FutureModuleResult,
    LyricsTranscriptionResult,
    ModuleStatus,
    TranscriptSegment,
    WordTimestampItem,
)
from engines.model_manager import clear_model_cache, register_cache_cleaner

WHISPER_MODEL_MAP: dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "gujarati-ct2": "ukta-app/whisper-gujarati-ct2",
}

_WHISPER_LOCK = threading.Lock()
_LOADED_WHISPER: dict[str, Any] = {}

# Common Whisper silence/outro hallucination patterns observed on non-speech music frames
_BOILERPLATE_HALLUCINATIONS: tuple[str, ...] = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subscribe to my channel",
    "like and subscribe",
    "subtitles by",
    "amara.org",
    "www.",
    "http://",
    "https://",
    "copyright",
)


def clear_whisper_cache() -> None:
    """Release cached faster-whisper models cleanly."""
    with _WHISPER_LOCK:
        _LOADED_WHISPER.clear()
    gc.collect()


register_cache_cleaner("whisper", clear_whisper_cache)


def resolve_whisper_model_id(model_choice: str) -> str:
    """Map UI alias ('tiny', 'base', 'small', 'gujarati-ct2') or raw HF repo ID."""
    key = (model_choice or "small").strip()
    return WHISPER_MODEL_MAP.get(key, key)


def _get_whisper_model(
    model_choice: str = "small",
    compute_type: str = "int8",
    local_files_only: bool = False,
) -> tuple[Any, float]:
    """Load faster-whisper cleanly, evicting conflicting Phase 3/4/6 heavy models first."""
    model_id = resolve_whisper_model_id(model_choice)
    cache_key = f"{model_id}::cpu::{compute_type}"
    with _WHISPER_LOCK:
        if cache_key in _LOADED_WHISPER:
            return _LOADED_WHISPER[cache_key], 0.0

        # Avoid simultaneous heavy model residency (AST / CLAP / HDemucs / Translation / Sentiment)
        clear_model_cache(exclude_cleaner="whisper")
        _LOADED_WHISPER.clear()

        t0 = time.perf_counter()
        from faster_whisper import WhisperModel

        arg_name = model_choice if model_choice in {"tiny", "base", "small", "medium"} else model_id
        model = WhisperModel(
            arg_name,
            device="cpu",
            compute_type=compute_type,
            local_files_only=local_files_only,
        )
        _LOADED_WHISPER[cache_key] = model
        return model, round(time.perf_counter() - t0, 3)


def _has_degenerate_internal_loop(text: str) -> bool:
    """Detect degenerate intra-segment token/phrase looping (e.g., 4+ identical consecutive n-grams)."""
    cleaned = re.sub(r"[^\w\u0900-\u097F\u0A80-\u0AFF\s]", " ", text.lower()).strip()
    tokens = cleaned.split()
    if len(tokens) < 6:
        return False
    for n in (1, 2, 3):
        if len(tokens) < n * 4:
            continue
        ngrams = [tuple(tokens[i : i + n]) for i in range(0, len(tokens) - n + 1, n)]
        if not ngrams:
            continue
        run = 1
        for i in range(1, len(ngrams)):
            if ngrams[i] == ngrams[i - 1]:
                run += 1
                if run >= 4:
                    return True
            else:
                run = 1
    # Check extreme single-token dominance within a single long segment
    if len(tokens) >= 10:
        _, top_cnt = Counter(tokens).most_common(1)[0]
        if top_cnt / float(len(tokens)) >= 0.68:
            return True
    return False


def _is_boilerplate_hallucination(text: str) -> bool:
    low = text.strip().lower()
    if not low or len(re.sub(r"[\W_]+", "", low)) == 0:
        return True
    return any(pat in low for pat in _BOILERPLATE_HALLUCINATIONS)


def _check_audio_vocal_presence(y_16k: np.ndarray, vocal_activity_ratio: Optional[float] = None) -> tuple[bool, dict[str, Any], Optional[str]]:
    """Pre-check signal amplitude, spectral variance, and vocal cues before running Whisper."""
    if y_16k.size < 1600:
        return False, {"reason": "audio_too_short"}, "Audio is too short for transcription."

    rms = float(np.sqrt(np.mean(np.square(y_16k))))
    if rms < 1e-4:
        return False, {"rms": rms}, "Audio signal is silent or near-zero amplitude."

    # Reject pure monotonous single-tone sine waves / calibration tones cleanly
    S = np.abs(librosa.stft(y_16k[: min(len(y_16k), 16000 * 30)], n_fft=1024, hop_length=512))
    flatness = float(np.median(librosa.feature.spectral_flatness(S=S + 1e-10)))
    # Check spectral flux across frames (pure static sine wave has ~0 temporal flux)
    flux = float(np.mean(np.abs(np.diff(S, axis=1)))) / (float(np.mean(S)) + 1e-8)

    diag = {
        "rms_16k": round(rms, 6),
        "spectral_flatness_median": round(flatness, 5),
        "normalized_spectral_flux": round(flux, 5),
        "vocal_activity_ratio_hint": vocal_activity_ratio,
    }
    if flux < 0.04 and flatness < 0.02:
        return False, diag, "Signal appears to be a static steady-state tone rather than speech or singing."

    if vocal_activity_ratio is not None and vocal_activity_ratio < 0.04:
        return False, diag, (
            f"Isolated vocal activity ratio is {vocal_activity_ratio:.2%}; "
            "track appears primarily instrumental without intelligible singing."
        )
    return True, diag, None


def extract_lyrics(
    y_mono: np.ndarray,
    sr: int,
    y_isolated_vocal: Optional[np.ndarray] = None,
    vocal_sr: Optional[int] = None,
    source_mode: str = "auto",
    language_hint: str = "auto",
    model_choice: str = "small",
    compute_type: str = "int8",
    vocal_activity_ratio: Optional[float] = None,
    local_files_only: bool = False,
    unload_after: bool = False,
    enabled: bool = True,
) -> LyricsTranscriptionResult:
    """Run local faster-whisper transcription with hallucination filtering and word timestamps."""
    base_limitations = [
        "Whisper models are trained predominantly on speech; melodic singing, melisma, vocal backing layers, and accompaniment bleed increase Word/Character Error Rates.",
        "Whisper is prone to decoding Devanagari/Latin phonetic approximations on Gujarati unless using a Gujarati-tuned model ('gujarati-ct2'); verify scripts manually.",
        "Model log-probabilities and language scores are uncalibrated model telemetry, NOT calibrated accuracy probabilities.",
    ]

    resolved_model_id = resolve_whisper_model_id(model_choice)
    req_lang = (language_hint or "auto").strip().lower()

    if not enabled:
        return LyricsTranscriptionResult(
            status=ModuleStatus.DISABLED,
            display_status="Not run (Disabled in profile)",
            model_name=resolved_model_id,
            model_version=model_choice,
            source_used="unavailable",
            requested_language=req_lang,
            limitations=base_limitations,
        )

    # Select audio buffer cleanly (never repeat heavy separation here)
    if source_mode == "isolated_vocal" and (y_isolated_vocal is None or y_isolated_vocal.size == 0):
        return LyricsTranscriptionResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="No isolated vocal stem",
            model_name=resolved_model_id,
            model_version=model_choice,
            source_used="unavailable",
            requested_language=req_lang,
            limitations=base_limitations,
            unable_to_determine_reason="Isolated vocal stem requested, but neural source separation has not been run for this track.",
        )

    if source_mode in {"auto", "isolated_vocal"} and y_isolated_vocal is not None and y_isolated_vocal.size > 0:
        src_arr = np.asarray(y_isolated_vocal, dtype=np.float32)
        src_sr = int(vocal_sr or sr)
        src_used = "isolated_vocal_stem"
    else:
        src_arr = np.asarray(y_mono, dtype=np.float32)
        src_sr = int(sr)
        src_used = "original_mix"

    if src_arr.ndim > 1:
        src_arr = np.mean(src_arr, axis=0).astype(np.float32)

    y_16k = librosa.resample(src_arr, orig_sr=src_sr, target_sr=16000).astype(np.float32) if src_sr != 16000 else src_arr

    ok_audio, q_diag, reject_reason = _check_audio_vocal_presence(y_16k, vocal_activity_ratio=vocal_activity_ratio)
    if not ok_audio:
        return LyricsTranscriptionResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="No intelligible vocals detected",
            model_name=resolved_model_id,
            model_version=model_choice,
            source_used=src_used,
            requested_language=req_lang,
            quality_indicators=q_diag,
            limitations=base_limitations,
            unable_to_determine_reason=reject_reason,
        )

    t0 = time.perf_counter()
    try:
        model, load_sec = _get_whisper_model(
            model_choice=model_choice,
            compute_type=compute_type,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        return LyricsTranscriptionResult(
            status=ModuleStatus.FAILED,
            display_status="Model unavailable",
            model_name=resolved_model_id,
            model_version=model_choice,
            source_used=src_used,
            requested_language=req_lang,
            quality_indicators=q_diag,
            limitations=base_limitations,
            unable_to_determine_reason=f"Whisper model failed to load ({exc}). Ensure weights are cached or network is enabled.",
        )

    lang_arg = None if req_lang == "auto" else req_lang

    # When language is auto, split across genuine silence pauses (>= 0.45s) so Whisper
    # doesn't lock onto the first phrase's language and drop subsequent code-switched segments.
    chunks: list[tuple[float, float]] = [(0.0, round(len(y_16k) / 16000.0, 3))]
    if lang_arg is None and (len(y_16k) / 16000.0) > 4.5:
        try:
            intervals = librosa.effects.split(y_16k, top_db=34, frame_length=2048, hop_length=512)
            merged: list[list[float]] = []
            for st_i, ed_i in intervals:
                s_t, e_t = st_i / 16000.0, ed_i / 16000.0
                if not merged:
                    merged.append([s_t, e_t])
                elif (s_t - merged[-1][1]) < 0.45 and (e_t - merged[-1][0]) <= 28.0:
                    merged[-1][1] = e_t
                else:
                    merged.append([s_t, e_t])
            cand = [(round(a, 3), round(b, 3)) for a, b in merged if (b - a) >= 0.8]
            if 1 <= len(cand) <= 24:
                chunks = cand
        except Exception:
            pass

    raw_seg_tuples: list[tuple[float, Any, str, Optional[float]]] = []
    det_lang_counts: Counter[str] = Counter()
    det_lang_probs: list[float] = []

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"faster_whisper\.feature_extractor")
            for c_st, c_ed in chunks:
                s_idx = max(0, int(c_st * 16000))
                e_idx = min(len(y_16k), int(c_ed * 16000))
                sub_arr = y_16k if len(chunks) == 1 else y_16k[s_idx:e_idx]
                if sub_arr.size < 1600:
                    continue
                seg_gen, c_info = model.transcribe(
                    sub_arr,
                    language=lang_arg,
                    word_timestamps=True,
                    beam_size=5,
                    condition_on_previous_text=False,
                    vad_filter=False,
                )
                c_lang = str(getattr(c_info, "language", None) or req_lang or "unknown")
                c_prob = getattr(c_info, "language_probability", None)
                c_eff_lang = req_lang if req_lang != "auto" else c_lang
                if c_lang and c_lang != "unknown":
                    det_lang_counts[c_lang] += max(1.0, c_ed - c_st)
                if c_prob is not None:
                    det_lang_probs.append(float(c_prob))
                offset = 0.0 if len(chunks) == 1 else c_st
                for seg in seg_gen:
                    raw_seg_tuples.append((offset, seg, c_eff_lang, c_prob))
    except Exception as exc:
        return LyricsTranscriptionResult(
            status=ModuleStatus.FAILED,
            display_status="Transcription failed",
            model_name=resolved_model_id,
            model_version=model_choice,
            source_used=src_used,
            requested_language=req_lang,
            quality_indicators=q_diag,
            limitations=base_limitations,
            unable_to_determine_reason=f"Whisper inference error: {exc}",
        )
    finally:
        if unload_after:
            clear_whisper_cache()

    # Do NOT present a user-forced language probability (often 1.0) as detection or transcription accuracy
    lang_selection_mode = "automatic_detected" if req_lang == "auto" else "manual_forced"
    det_lang = det_lang_counts.most_common(1)[0][0] if det_lang_counts else (None if req_lang == "auto" else req_lang)
    det_lang_prob = round(float(np.mean(det_lang_probs)), 4) if (req_lang == "auto" and det_lang_probs) else None
    seg_lang_default = req_lang if req_lang != "auto" else (det_lang or "unknown")
    is_gujarati_asr = (req_lang == "gu") or (model_choice == "gujarati-ct2") or (seg_lang_default == "gu")

    q_diag["language_selection_mode"] = lang_selection_mode
    if is_gujarati_asr:
        base_limitations.insert(
            0,
            "Experimental / Limited-Quality Gujarati ASR: Observed OpenSLR Gujarati spoken CER ranged ~7.9%–97.4% (singing is unvalidated). Use the Manual Lyrics Editor to verify Gujarati script.",
        )

    machine_segs: list[TranscriptSegment] = []
    active_segs: list[TranscriptSegment] = []
    seen_texts: Counter[str] = Counter()
    rejected_count = 0

    for idx, (offset, seg, chunk_lang, _chunk_prob) in enumerate(raw_seg_tuples, start=1):
        txt = (getattr(seg, "text", "") or "").strip()
        st_sec = round(offset + float(getattr(seg, "start", 0.0)), 2)
        ed_sec = round(offset + float(getattr(seg, "end", st_sec)), 2)
        avg_lp = round(float(seg.avg_logprob), 3) if getattr(seg, "avg_logprob", None) is not None else None
        nsp = round(float(seg.no_speech_prob), 3) if getattr(seg, "no_speech_prob", None) is not None else None
        comp = round(float(seg.compression_ratio), 3) if getattr(seg, "compression_ratio", None) is not None else None

        words: list[WordTimestampItem] = []
        for w in getattr(seg, "words", None) or []:
            wt = (getattr(w, "word", "") or "").strip()
            if wt:
                words.append(
                    WordTimestampItem(
                        word=wt,
                        start_sec=round(offset + float(w.start), 2),
                        end_sec=round(offset + float(w.end), 2),
                    )
                )

        hall_reason: Optional[str] = None
        if not txt or len(txt) < 2:
            hall_reason = "empty_or_trivial_segment"
        elif _is_boilerplate_hallucination(txt):
            hall_reason = "boilerplate_non_lyric_hallucination"
        elif nsp is not None and avg_lp is not None and nsp > 0.72 and avg_lp < -1.10:
            hall_reason = f"high_no_speech_and_low_logprob (no_speech={nsp}, logprob={avg_lp})"
        elif avg_lp is not None and avg_lp < -1.65:
            hall_reason = f"extremely_low_token_logprob ({avg_lp})"
        elif _has_degenerate_internal_loop(txt):
            hall_reason = "degenerate_intra_segment_ngram_looping"
        elif comp is not None and comp > 2.65 and avg_lp is not None and avg_lp < -0.95:
            hall_reason = f"high_compression_low_logprob (ratio={comp}, logprob={avg_lp})"

        is_hall = hall_reason is not None
        if is_hall:
            rejected_count += 1

        uncertain = bool(
            not is_hall
            and (
                (avg_lp is not None and avg_lp < -0.85)
                or (nsp is not None and nsp > 0.50)
            )
        )

        norm_key = normalize_text_for_scoring(txt)
        seen_texts[norm_key] += 1
        repeated_chorus = bool(not is_hall and norm_key and seen_texts[norm_key] > 1 and len(norm_key.split()) >= 2)

        item = TranscriptSegment(
            segment_id=idx,
            start_sec=st_sec,
            end_sec=max(st_sec, ed_sec),
            text=txt,
            language=chunk_lang or seg_lang_default,
            avg_logprob=avg_lp,
            no_speech_prob=nsp,
            compression_ratio=comp,
            hallucination_flag=is_hall,
            hallucination_reason=hall_reason,
            is_uncertain=uncertain,
            is_repeated_chorus=repeated_chorus,
            words=words,
        )
        machine_segs.append(item)
        if not is_hall:
            active_segs.append(item.model_copy(deep=True))

    inf_sec = round(time.perf_counter() - t0, 3)

    if not active_segs:
        return LyricsTranscriptionResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="No verified lyrics detected (Instrumental / Rejected)",
            model_name=resolved_model_id,
            model_version=model_choice,
            source_used=src_used,
            requested_language=req_lang,
            detected_language=det_lang,
            language_probability=round(float(det_lang_prob), 4) if det_lang_prob is not None else None,
            machine_segments=machine_segs,
            active_segments=[],
            rejected_hallucination_count=rejected_count,
            quality_indicators={**q_diag, "load_time_sec": load_sec, "raw_segment_count": len(machine_segs)},
            limitations=base_limitations,
            unable_to_determine_reason=(
                "No segment passed speech/vocal & hallucination rejection criteria "
                "(recording may be purely instrumental, low vocal clarity, or unvoiced)."
            ),
            inference_time_sec=inf_sec,
        )

    avg_lp_all = [s.avg_logprob for s in active_segs if s.avg_logprob is not None]
    nsp_all = [s.no_speech_prob for s in active_segs if s.no_speech_prob is not None]
    full_txt = "\n".join(s.text for s in active_segs)

    q_diag.update(
        {
            "load_time_sec": load_sec,
            "raw_segment_count": len(machine_segs),
            "accepted_segment_count": len(active_segs),
            "rejected_hallucination_count": rejected_count,
            "mean_avg_logprob": round(float(np.mean(avg_lp_all)), 3) if avg_lp_all else None,
            "mean_no_speech_prob": round(float(np.mean(nsp_all)), 3) if nsp_all else None,
            "uncertain_segment_count": sum(1 for s in active_segs if s.is_uncertain),
            "repeated_chorus_segments": sum(1 for s in active_segs if s.is_repeated_chorus),
        }
    )

    has_uncertain = any(s.is_uncertain for s in active_segs)
    status = ModuleStatus.PARTIAL if (has_uncertain or is_gujarati_asr) else ModuleStatus.COMPLETED
    gu_tag = " [Experimental/Limited-Quality]" if is_gujarati_asr else ""
    disp = f"{len(active_segs)} segment(s) • {seg_lang_default.upper()}{gu_tag}" + (" (partial/uncertain)" if (has_uncertain and not is_gujarati_asr) else "")

    return LyricsTranscriptionResult(
        status=status,
        display_status=disp,
        model_name=resolved_model_id,
        model_version=model_choice,
        source_used=src_used,
        requested_language=req_lang,
        detected_language=det_lang,
        language_probability=round(float(det_lang_prob), 4) if det_lang_prob is not None else None,
        machine_segments=machine_segs,
        active_segments=active_segs,
        machine_full_text=full_txt,
        active_full_text=full_txt,
        has_user_edits=False,
        rejected_hallucination_count=rejected_count,
        quality_indicators=q_diag,
        stale_downstream=False,
        limitations=base_limitations,
        inference_time_sec=inf_sec,
    )


def apply_user_transcript_edits(
    lyrics_res: LyricsTranscriptionResult,
    edited_segments: list[TranscriptSegment],
) -> LyricsTranscriptionResult:
    """Save user-corrected segments without overwriting machine_segments/machine_full_text."""
    cleaned: list[TranscriptSegment] = []
    for idx, seg in enumerate(edited_segments, start=1):
        st = max(0.0, float(seg.start_sec))
        ed = max(st, float(seg.end_sec))
        txt = (seg.text or "").strip()
        if not txt:
            continue
        cleaned.append(
            seg.model_copy(
                update={
                    "segment_id": idx,
                    "start_sec": round(st, 2),
                    "end_sec": round(ed, 2),
                    "text": txt,
                    "is_user_edited": True,
                }
            )
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    active_txt = "\n".join(s.text for s in cleaned)
    return lyrics_res.model_copy(
        update={
            "status": ModuleStatus.COMPLETED if cleaned else ModuleStatus.UNABLE_TO_DETERMINE,
            "display_status": f"{len(cleaned)} segment(s) (User Edited)" if cleaned else "Empty after edits",
            "active_segments": cleaned,
            "active_full_text": active_txt,
            "has_user_edits": True,
            "last_edited_at": now_iso,
            "stale_downstream": True,
        }
    )


def restore_machine_transcript(lyrics_res: LyricsTranscriptionResult) -> LyricsTranscriptionResult:
    """Restore original machine-generated accepted segments cleanly."""
    restored = [s.model_copy(deep=True) for s in lyrics_res.machine_segments if not s.hallucination_flag]
    active_txt = "\n".join(s.text for s in restored)
    return lyrics_res.model_copy(
        update={
            "status": ModuleStatus.COMPLETED if restored else ModuleStatus.UNABLE_TO_DETERMINE,
            "display_status": f"{len(restored)} segment(s) (Restored Machine)" if restored else "No machine segments",
            "active_segments": restored,
            "active_full_text": active_txt,
            "has_user_edits": False,
            "last_edited_at": datetime.now(timezone.utc).isoformat(),
            "stale_downstream": True,
        }
    )


def create_manual_transcript(
    raw_text: str,
    duration_sec: float = 30.0,
    language: str = "en",
) -> LyricsTranscriptionResult:
    """Create structured segments from manually entered lyrics (zero fabrication)."""
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    if not lines:
        return LyricsTranscriptionResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="No manual lyrics provided",
            source_used="manual_entry",
        )
    step = max(1.0, float(duration_sec) / float(len(lines)))
    segs: list[TranscriptSegment] = []
    for i, ln in enumerate(lines, start=1):
        st = round((i - 1) * step, 2)
        ed = round(min(float(duration_sec), i * step) if duration_sec > 0 else st + 3.0, 2)
        segs.append(
            TranscriptSegment(
                segment_id=i,
                start_sec=st,
                end_sec=max(st + 0.5, ed),
                text=ln,
                language=language,
                is_user_edited=True,
            )
        )
    now_iso = datetime.now(timezone.utc).isoformat()
    return LyricsTranscriptionResult(
        status=ModuleStatus.COMPLETED,
        display_status=f"{len(segs)} manual segment(s) • {language.upper()}",
        model_name="User Manual Entry",
        model_version="manual",
        source_used="manual_entry",
        requested_language=language,
        detected_language=language,
        machine_segments=[],
        active_segments=segs,
        machine_full_text="",
        active_full_text="\n".join(lines),
        has_user_edits=True,
        last_edited_at=now_iso,
        stale_downstream=True,
        limitations=["Lyrics were entered manually by the user rather than transcribed automatically."],
    )


# --- Multilingual Text Normalization & WER / CER Metrics (Section 16) ---

def normalize_text_for_scoring(text: str) -> str:
    """Unicode NFC normalization, punctuation removal, and whitespace cleanup across EN/HI/GU.

    Methodology:
    - Apply Unicode NFC normalization so decomposed vowel signs/matras match standard forms.
    - Unify Devanagari Danda ('।', '॥') and Gujarati/ASCII punctuation into spaces.
    - Lowercase Latin characters cleanly without altering Devanagari/Gujarati codepoints.
    """
    txt = unicodedata.normalize("NFC", text or "")
    txt = txt.replace("।", " ").replace("॥", " ")
    # Strip punctuation while preserving letters/digits/combining marks (Devanagari/Gujarati matras/anusvara)
    cleaned_chars = []
    for ch in txt:
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S")):
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch.lower())
    return " ".join("".join(cleaned_chars).split())


def _edit_distance(ref_seq: list[str], hyp_seq: list[str]) -> int:
    m, n = len(ref_seq), len(hyp_seq)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            if ref_seq[i - 1] == hyp_seq[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def compute_wer_cer(reference: str, hypothesis: str) -> dict[str, Optional[float]]:
    """Compute Word Error Rate (WER) and Character Error Rate (CER) after NFC normalization."""
    ref_norm = normalize_text_for_scoring(reference)
    hyp_norm = normalize_text_for_scoring(hypothesis)
    if not ref_norm:
        return {"wer": None, "cer": None}
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = _edit_distance(ref_words, hyp_words) / float(max(1, len(ref_words)))

    ref_chars = list(ref_norm.replace(" ", ""))
    hyp_chars = list(hyp_norm.replace(" ", ""))
    cer = _edit_distance(ref_chars, hyp_chars) / float(max(1, len(ref_chars)))
    return {"wer": round(wer, 4), "cer": round(cer, 4)}


def run_lyrics_extraction(*_args, **_kwargs) -> FutureModuleResult:
    """Legacy Phase 1-5 stub wrapper."""
    return FutureModuleResult(
        module_name="lyrics_extraction",
        status=ModuleStatus.NOT_CONFIGURED,
        display_status="Use extract_lyrics()",
    )
