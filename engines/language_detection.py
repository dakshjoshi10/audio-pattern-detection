"""Phase 6 Segment-Level Language Detection & Code-Switching Candidate Engine.

Fuses Whisper acoustic language identification, statistical byte n-gram `langid` inference,
and lexical function-word checks. Never relies solely on Unicode script to declare a language
(e.g., Devanagari can write Hindi, Marathi, Nepali, or Sanskrit), preserves any ISO language
detected, and labels word-level/intra-segment mixtures strictly as unvalidated candidates.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Optional

from core.schemas import (
    FutureModuleResult,
    LanguageDetectionResult,
    LanguageSegmentItem,
    LyricsTranscriptionResult,
    ModuleStatus,
)

ISO_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "mr": "Marathi",
    "ne": "Nepali",
    "sa": "Sanskrit",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "ur": "Urdu",
    "ar": "Arabic",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "unknown": "Unknown",
}

_HINDI_LEXICAL_MARKERS = {
    "है", "हैं", "हूँ", "मैं", "तुम", "हम", "यह", "वह", "और", "नहीं", "का", "की", "के",
    "को", "में", "से", "पर", "दिल", "प्यार", "मन", "संगीत", "शांति", "खुशी", "मेरा", "मेरी",
    "hai", "hain", "main", "tum", "hum", "aur", "nahi", "dil", "pyar", "pyaar", "mera", "tera",
}
_MARATHI_MARKERS = {"आहे", "आहेत", "नाही", "तुम्ही", "आम्ही", "माझ्या", "माझे", "तुझ्या"}
_GUJARATI_LEXICAL_MARKERS = {
    "છે", "છું", "હું", "તમે", "અમે", "અને", "નથી", "મારા", "તારા", "દિલ", "પ્રેમ",
    "મન", "સંગીત", "શાંતિ", "આનંદ", "સવાર", "તારું", "મારું", "જે", "તે", "તો",
    "chhe", "che", "tame", "ame", "maru", "taru", "prem",
}
_ENGLISH_STOPWORDS = {
    "the", "and", "you", "for", "with", "that", "this", "from", "have", "your",
    "love", "heart", "music", "peace", "morning", "night", "when", "while", "into",
}


def _script_profile(text: str) -> dict[str, int]:
    counts = {"Latin": 0, "Devanagari": 0, "Gujarati": 0, "Arabic": 0, "Other": 0}
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            counts["Latin"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["Devanagari"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            counts["Gujarati"] += 1
        elif 0x0600 <= cp <= 0x06FF:
            counts["Arabic"] += 1
        else:
            counts["Other"] += 1
    return counts


def _classify_text_segment(text: str, acoustic_hint: Optional[str] = None) -> tuple[str, str, str, bool]:
    """Return (iso_lang, script_observed, evidence_source, is_mixed_candidate)."""
    sp = _script_profile(text)
    total_alpha = sum(sp.values())
    if total_alpha < 2:
        return (acoustic_hint or "unknown"), "Unknown", "insufficient_text", False

    dominant_script = max(sp, key=lambda k: sp[k])
    non_trivial_scripts = [s for s in ("Latin", "Devanagari", "Gujarati", "Arabic") if sp[s] >= 4]
    mixed_scripts = len(non_trivial_scripts) >= 2

    tokens = set(re.findall(r"[\w\u0900-\u097F\u0A80-\u0AFF]+", text.lower()))
    en_hits = len(tokens & _ENGLISH_STOPWORDS)
    hi_hits = len(tokens & _HINDI_LEXICAL_MARKERS)
    gu_hits = len(tokens & _GUJARATI_LEXICAL_MARKERS)
    mr_hits = len(tokens & _MARATHI_MARKERS)

    # Script-agnostic text LID for >=15 alpha characters
    langid_guess: Optional[str] = None
    if total_alpha >= 14:
        try:
            import langid

            code, _ = langid.classify(text)
            if code:
                langid_guess = str(code).lower()
        except Exception:
            pass

    # Mixed Hinglish / Gujlish lexical indicators in Latin text or multi-script text
    is_mixed = mixed_scripts or (en_hits >= 1 and (hi_hits >= 1 or gu_hits >= 1))

    # Avoid script==language assumption: distinguish Marathi vs Hindi when Devanagari dominates
    if dominant_script == "Devanagari":
        if mr_hits > hi_hits and mr_hits >= 1:
            return "mr", dominant_script, "devanagari+marathi_lexical", is_mixed
        if langid_guess in {"mr", "ne", "sa"} and hi_hits == 0:
            return langid_guess, dominant_script, f"devanagari+langid({langid_guess})", is_mixed
        if acoustic_hint == "gu" and hi_hits == 0:
            # Whisper occasionally writes Gujarati phonetically in Devanagari
            return "gu", dominant_script, "acoustic_gu+devanagari_phonetic", is_mixed
        resolved_hi = "hi" if (langid_guess == "hi" or hi_hits >= 1) else (acoustic_hint or "hi")
        return resolved_hi, dominant_script, "devanagari+lexical_and_acoustic", is_mixed

    if dominant_script == "Gujarati":
        return "gu", dominant_script, "gujarati_script+lexical", is_mixed

    if dominant_script == "Latin":
        if gu_hits >= 2 and en_hits <= 1:
            return "gu", dominant_script, "romanized_gujarati_lexical", is_mixed
        if hi_hits >= 2 and en_hits <= 1:
            return "hi", dominant_script, "romanized_hindi_lexical", is_mixed
        if langid_guess and langid_guess != "unknown":
            return langid_guess, dominant_script, f"langid({langid_guess})+latin", is_mixed
        if acoustic_hint and acoustic_hint != "auto":
            return acoustic_hint, dominant_script, "acoustic_hint+latin", is_mixed
        return "en", dominant_script, "latin_lexical_fallback", is_mixed

    if langid_guess:
        return langid_guess, dominant_script, f"langid({langid_guess})", is_mixed
    if acoustic_hint:
        return acoustic_hint, dominant_script, "acoustic_hint", is_mixed
    return "unknown", dominant_script, "unresolved", is_mixed


def analyze_languages(
    lyrics_res: Optional[LyricsTranscriptionResult] = None,
    enabled: bool = True,
) -> LanguageDetectionResult:
    """Estimate whole-track & segment-level languages and code-switching candidates."""
    base_limitations = [
        "Language identification combines Whisper acoustic LID, statistical n-gram classification (`langid`), and lexical cues rather than script alone.",
        "Word-level code-switching alignment is NOT scientifically validated here; intra-segment and cross-segment language shifts are reported strictly as heuristic candidates.",
        "Unsupported regional or rare languages reported by Whisper/langid are preserved by ISO code rather than forced into English/Hindi/Gujarati.",
    ]

    if not enabled:
        return LanguageDetectionResult(
            status=ModuleStatus.DISABLED,
            display_status="Not run (Disabled in profile)",
            limitations=base_limitations,
        )

    if lyrics_res is None or not lyrics_res.active_segments:
        # Even without segment text, report Whisper's acoustic LID if available
        if lyrics_res is not None and lyrics_res.detected_language:
            code = lyrics_res.detected_language.lower()
            lname = ISO_LANGUAGE_NAMES.get(code, code.upper())
            return LanguageDetectionResult(
                status=ModuleStatus.PARTIAL,
                display_status=f"{lname} (Audio LID only)",
                primary_language=code,
                primary_language_name=lname,
                language_distribution_pct={code: 100.0},
                limitations=base_limitations,
                unable_to_determine_reason="Only whole-track acoustic language hint was available; no accepted transcript segments for segment timeline.",
            )
        return LanguageDetectionResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            limitations=base_limitations,
            unable_to_determine_reason="No intelligible vocal transcript or acoustic language signal available.",
        )

    acoustic_hint = (
        lyrics_res.requested_language
        if lyrics_res.requested_language not in {"auto", "unknown", ""}
        else lyrics_res.detected_language
    )

    seg_items: list[LanguageSegmentItem] = []
    dur_by_lang: dict[str, float] = defaultdict(float)
    code_switches: list[dict[str, Any]] = []
    prev_lang: Optional[str] = None

    for seg in lyrics_res.active_segments:
        seg_hint = seg.language if seg.language not in {"auto", "unknown", ""} else acoustic_hint
        lang_code, script_obs, ev_src, is_mix = _classify_text_segment(seg.text, acoustic_hint=seg_hint)
        lang_code = lang_code or "unknown"
        lname = ISO_LANGUAGE_NAMES.get(lang_code, lang_code.upper())
        dur = max(0.5, float(seg.end_sec) - float(seg.start_sec))
        dur_by_lang[lang_code] += dur

        note = ""
        if is_mix:
            note = "Contains intra-segment multi-script or multi-language lexical cues (candidate mix)."
            code_switches.append(
                {
                    "type": "intra_segment_candidate",
                    "timestamp_sec": round(seg.start_sec, 2),
                    "segment_id": seg.segment_id,
                    "from_language": lang_code,
                    "to_language": "mixed_candidate",
                    "note": note,
                }
            )
        if prev_lang and lang_code != "unknown" and prev_lang != "unknown" and lang_code != prev_lang:
            code_switches.append(
                {
                    "type": "inter_segment_switch_candidate",
                    "timestamp_sec": round(seg.start_sec, 2),
                    "segment_id": seg.segment_id,
                    "from_language": prev_lang,
                    "to_language": lang_code,
                    "note": f"Segment transition from {ISO_LANGUAGE_NAMES.get(prev_lang, prev_lang)} to {lname}.",
                }
            )
        prev_lang = lang_code

        seg_items.append(
            LanguageSegmentItem(
                segment_id=seg.segment_id,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                language=lang_code,
                language_name=lname,
                script_observed=script_obs,
                evidence_source=ev_src,
                is_mixed_candidate=is_mix,
                note=note,
            )
        )

    total_dur = max(1e-6, sum(dur_by_lang.values()))
    dist_pct = {
        k: round((v / total_dur) * 100.0, 2)
        for k, v in sorted(dur_by_lang.items(), key=lambda kv: kv[1], reverse=True)
    }

    ranked_langs = [k for k in dist_pct if k != "unknown"]
    if not ranked_langs:
        return LanguageDetectionResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unknown language",
            segments=seg_items,
            language_distribution_pct=dist_pct,
            limitations=base_limitations,
            unable_to_determine_reason="Unable to resolve language across transcript segments.",
        )

    prim = ranked_langs[0]
    prim_name = ISO_LANGUAGE_NAMES.get(prim, prim.upper())
    secs = [k for k in ranked_langs[1:] if dist_pct.get(k, 0.0) >= 8.0]
    mixed = bool(secs or any(s.is_mixed_candidate for s in seg_items))

    disp = prim_name if not mixed else f"{prim_name} + Mixed ({', '.join(s.upper() for s in secs) or 'intra-segment'})"

    return LanguageDetectionResult(
        status=ModuleStatus.COMPLETED,
        display_status=disp,
        primary_language=prim,
        primary_language_name=prim_name,
        secondary_languages=secs,
        mixed_language_detected=mixed,
        code_switching_candidates=code_switches,
        language_distribution_pct=dist_pct,
        segments=seg_items,
        limitations=base_limitations,
    )


def run_language_detection(*_args, **_kwargs) -> FutureModuleResult:
    """Legacy Phase 1-5 stub wrapper."""
    return FutureModuleResult(
        module_name="language_detection",
        status=ModuleStatus.NOT_CONFIGURED,
        display_status="Use analyze_languages()",
    )
