"""Phase 6 Multilingual Lyrical Theme Analysis Engine (Heuristic Evidence-Linked Lexicon).

Covers all 14 target themes across English, Hindi (Devanagari & transliterated), and Gujarati.
Explicitly labels all scores as uncalibrated heuristic keyword match indicators and links
every matched theme directly to segment IDs and lyric excerpts.
"""

from __future__ import annotations

import re
from typing import Optional

from core.schemas import (
    LyricalThemeItem,
    LyricalThemeResult,
    LyricsTranscriptionResult,
    ModuleStatus,
)

# 14 Target Themes with curated EN / HI / GU keyword indicators
THEME_LEXICON: dict[str, tuple[str, ...]] = {
    "Love": ("love", "beloved", "affection", "प्यार", "इश्क", "प्रेम", "मोहब्बत", "pyar", "pyaar", "પ્રેમ", "વ્હાલ"),
    "Romance": ("romance", "romantic", "kiss", "embrace", "darling", "चाहत", "मोहब्बत", "मेहबूब", "sajana", "રોમાંસ", "પ્રિયતમ"),
    "Separation": ("apart", "goodbye", "farewell", "lonely", "missing", "separation", "जुदाई", "बिरहा", "बिछड़", "अकेले", "judai", "વિરહ", "એકલતા", "જુદાઈ"),
    "Friendship": ("friend", "friendship", "companion", "buddy", "दोस्त", "दोस्ती", "यार", "यारी", "dost", "મિત્ર", "દોસ્ત", "દોસ્તી"),
    "Hope": ("hope", "dawn", "tomorrow", "believe", "faith", "आशा", "उम्मीद", "आस", "विश्वास", "umeed", "આશા", "વિશ્વાસ"),
    "Motivation": ("rise", "courage", "strength", "overcome", "victory", "fight", "हिम्मत", "हौसला", "जीत", "संघर्ष", "himmat", "હિંમત", "જીત", "સંઘર્ષ"),
    "Devotion": ("lord", "prayer", "worship", "bhajan", "aarti", "divine", "ભક્તિ", "ભજન", "પ્રાર્થના", "ઈશ્વર", "પ્રભુ", "ભગવાન", "ભરોસો", "ભક્ત", "भक्ति", "भजन", "प्रार्थना", "प्रभु", "भगवान", "ईश्वर", "राम", "कृष्ण", "શિવ", "કૃષ્ણ"),
    "Celebration": ("celebrate", "dance", "festival", "joy", "joyful", "party", "happy", "happiness", "उत्सव", "त्योहार", "जश्न", "खुशी", "नाच", "आनंद", "ઉત્સવ", "તહેવાર", "આનંદ", "ખુશી", "નાચ"),
    "Nostalgia": ("memory", "memories", "childhood", "yesterday", "remember", "याद", "यादें", "बचपन", "अतीत", "yaad", "યાદ", "યાદો", "બાળપણ"),
    "Sadness": ("tears", "sorrow", "pain", "cry", "broken", "grief", "दर्द", "आंसू", "उदास", "दुख", "गम", "dard", "દુઃખ", "દુખ", "આંસુ", "ઉદાસી"),
    "Nature": ("sun", "sunshine", "moon", "river", "rain", "sky", "wind", "flower", "ocean", "mountain", "सूरज", "चाँद", "नदी", "बारिश", "आसमान", "फूल", "समुद्र", "પવન", "નદી", "વરસાદ", "સવાર", "ચાંદ", "સૂરજ", "ફૂલ"),
    "Patriotism": ("nation", "motherland", "homeland", "flag", "freedom", "देश", "मातृभूमि", "वतन", "तिरंगा", "आज़ादी", "watan", "દેશ", "માતૃભૂમિ", "વતન", "આઝાદી"),
    "Spirituality": ("soul", "spirit", "meditation", "sacred", "eternal", "peace", "आत्मा", "ध्यान", "शांति", "मोक्ष", "चेतना", "આત્મા", "ધ્યાન", "શાંતિ", "ચેતના"),
    "Personal reflection": ("myself", "reflect", "journey", "silence", "destiny", "self", "सफर", "खामोशी", "जिंदगी", "खुद", "सोच", "જીવન", "મન", "સફર", "મૌન", "વિચાર"),
}


def analyze_lyrical_themes(
    lyrics_res: Optional[LyricsTranscriptionResult],
    enabled: bool = True,
) -> LyricalThemeResult:
    """Match multilingual lyrical themes strictly from active transcript segments with evidence links."""
    base_limitations = [
        "Theme scores are uncalibrated heuristic keyword/stem indicators, NOT neural semantic probabilities.",
        "Themes require literal or closely associated lexical evidence in the active transcript and never imply singer or listener beliefs.",
    ]

    if not enabled:
        return LyricalThemeResult(
            status=ModuleStatus.DISABLED,
            display_status="Not run (Disabled in profile)",
            limitations=base_limitations,
        )

    if lyrics_res is None or not lyrics_res.active_segments:
        return LyricalThemeResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            limitations=base_limitations,
            unable_to_determine_reason="No lyrics available for theme extraction.",
        )

    matched_items: list[LyricalThemeItem] = []
    for theme_name, keywords in THEME_LEXICON.items():
        seg_hits: list[int] = []
        kw_hits: list[str] = []
        excerpts: list[str] = []
        total_occurrences = 0

        for seg in lyrics_res.active_segments:
            low_txt = seg.text.lower()
            seg_matched = False
            for kw in keywords:
                if kw.isascii():
                    # Word-boundary matching for ASCII English/transliterated tokens
                    found = len(re.findall(rf"\b{re.escape(kw)}\b", low_txt))
                else:
                    found = low_txt.count(kw)
                if found > 0:
                    total_occurrences += found
                    if kw not in kw_hits:
                        kw_hits.append(kw)
                    seg_matched = True
            if seg_matched:
                seg_hits.append(seg.segment_id)
                if len(excerpts) < 3:
                    excerpts.append(f"[{seg.start_sec:.1f}s] {seg.text[:90]}")

        if seg_hits:
            # Bounded heuristic score in (0, 1] reflecting segment coverage + hit density
            seg_cov = len(seg_hits) / float(max(1, len(lyrics_res.active_segments)))
            dens = min(1.0, total_occurrences / 3.0)
            h_score = round(min(1.0, 0.55 * dens + 0.45 * seg_cov), 4)
            matched_items.append(
                LyricalThemeItem(
                    theme=theme_name,
                    heuristic_score=h_score,
                    matched_keywords=kw_hits[:8],
                    segment_ids=seg_hits,
                    evidence_excerpts=excerpts,
                )
            )

    matched_items.sort(key=lambda x: x.heuristic_score, reverse=True)
    if not matched_items:
        return LyricalThemeResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="No strong lexicon theme matched",
            themes=[],
            is_stale=bool(lyrics_res.stale_downstream),
            limitations=base_limitations,
            unable_to_determine_reason="No curated multilingual theme keywords matched in the active lyrics.",
        )

    return LyricalThemeResult(
        status=ModuleStatus.COMPLETED,
        display_status=f"{len(matched_items)} theme(s) (Heuristic)",
        themes=matched_items,
        is_stale=bool(lyrics_res.stale_downstream),
        limitations=base_limitations,
    )
