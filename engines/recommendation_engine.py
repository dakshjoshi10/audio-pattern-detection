"""Phase 3 Intelligent Listening-Context Recommendation Engine (Feature-Fusion Heuristics)."""

from __future__ import annotations

from typing import Optional

from core.schemas import (
    GenreAnalysisResult,
    InstrumentAnalysisResult,
    LyricalSentimentResult,
    LyricalThemeResult,
    ModuleStatus,
    MoodAnalysisResult,
    QualityAnalysisResult,
    RaagIntelligenceResult,
    RecommendationItem,
    RecommendationResult,
    RhythmAnalysisResult,
    SignalAnalysisResult,
    UserListeningPreferences,
    VocalIntelligenceResult,
    WellnessContextItem,
)

WELLNESS_TARGET_CONTEXTS: tuple[str, ...] = (
    "Relaxation",
    "Meditation",
    "Study",
    "Concentration",
    "Work",
    "Sleep preparation",
    "Exercise",
    "Motivation",
    "Yoga",
    "Leisure",
    "Devotional listening",
    "Personal reflection",
)

TARGET_CONTEXTS: tuple[str, ...] = (
    "Workout",
    "Running",
    "Travel",
    "Study",
    "Meditation",
    "Relaxation",
    "Celebration",
    "Wedding videos",
    "Gaming",
    "Cinematic content",
    "Social media videos",
    "Quiet listening",
)


def _clamp01(val: float) -> float:
    return round(max(0.0, min(1.0, val)), 4)


def generate_recommendations(
    signal: SignalAnalysisResult,
    rhythm: RhythmAnalysisResult,
    quality: QualityAnalysisResult,
    mood: Optional[MoodAnalysisResult] = None,
    genre: Optional[GenreAnalysisResult] = None,
    instruments: Optional[InstrumentAnalysisResult] = None,
    enabled: bool = True,
) -> RecommendationResult:
    """Generate transparent, feature-backed listening-context suitability heuristics."""
    if not enabled:
        return RecommendationResult(
            status=ModuleStatus.DISABLED,
            display_status="Disabled by user",
            limitations=["Listening recommendations were disabled in analysis options."],
        )

    if signal.rms_peak < 1e-5:
        return RecommendationResult(
            status=ModuleStatus.UNABLE_TO_DETERMINE,
            display_status="Unable to determine",
            limitations=["Silent audio has insufficient acoustic activity for context recommendations."],
            unable_to_determine_reason="Audio signal is silent.",
        )

    bpm = float(rhythm.bpm or 0.0)
    has_pulse = rhythm.bpm is not None and rhythm.status == ModuleStatus.COMPLETED
    rms = float(signal.rms_mean)
    centroid = float(signal.spectral_centroid_mean_hz)
    onset_mean = float(rhythm.onset_strength_mean)
    dyn_range = float(quality.dynamic_range_db)
    bass_pct = float(quality.band_energy_pct.get("bass", 0.0))

    mood_scores = mood.scores if mood else {}
    genre_scores = genre.scores if genre else {}
    inst_scores = instruments.scores if instruments else {}

    energetic_m = max(mood_scores.get("Energetic", 0.0), mood_scores.get("Motivational", 0.0))
    happy_m = mood_scores.get("Happy", 0.0)
    calm_m = max(mood_scores.get("Calm", 0.0), mood_scores.get("Peaceful", 0.0))
    devotional_m = mood_scores.get("Devotional", 0.0)
    mysterious_m = mood_scores.get("Mysterious", 0.0)
    romantic_m = mood_scores.get("Romantic", 0.0)

    edm_g = max(genre_scores.get("EDM", 0.0), genre_scores.get("Electronic", 0.0))
    pop_rock_g = max(genre_scores.get("Pop", 0.0), genre_scores.get("Rock", 0.0), genre_scores.get("Hip-hop", 0.0))
    classical_g = max(genre_scores.get("Classical", 0.0), genre_scores.get("Carnatic", 0.0))
    bollywood_g = genre_scores.get("Bollywood", 0.0)

    drums_i = max(inst_scores.get("Drums", 0.0), inst_scores.get("Tabla", 0.0))
    acoustic_i = max(inst_scores.get("Piano", 0.0), inst_scores.get("Flute", 0.0), inst_scores.get("Sitar", 0.0), inst_scores.get("Violin", 0.0))

    items: list[RecommendationItem] = []

    def add_item(ctx: str, score: float, sigs: list[str], reason: str) -> None:
        items.append(
            RecommendationItem(
                context=ctx,
                suitability_score=_clamp01(score),
                rationale=reason,
                supporting_signals=sigs,
            )
        )

    # 1. Workout
    tempo_fast = 1.0 if 118 <= bpm <= 165 else (0.55 if 95 <= bpm < 118 else 0.15)
    energy_norm = min(1.0, rms / 0.22)
    workout_sc = 0.42 * tempo_fast + 0.25 * energy_norm + 0.18 * min(1.0, onset_mean / 2.0) + 0.15 * min(1.0, energetic_m * 2.5 + edm_g + drums_i)
    add_item(
        "Workout",
        workout_sc,
        [f"BPM={bpm:.1f}" if has_pulse else "No clear pulse", f"RMS={rms:.3f}", f"Onset={onset_mean:.2f}"],
        f"Evaluated tempo ({bpm:.1f} BPM), drive (onset {onset_mean:.2f}), RMS energy ({rms:.3f}), and rhythmic/electronic cues.",
    )

    # 2. Running
    run_tempo = 1.0 if 140 <= bpm <= 185 else (0.65 if 120 <= bpm < 140 else 0.2)
    stable_bonus = 0.15 if (has_pulse and not rhythm.is_ambiguous) else 0.0
    run_sc = 0.45 * run_tempo + 0.25 * energy_norm + stable_bonus + 0.15 * min(1.0, drums_i * 2.0 + energetic_m * 2.0)
    add_item(
        "Running",
        run_sc,
        [f"BPM={bpm:.1f}" if has_pulse else "No clear pulse", f"Stability={rhythm.stability_label}"],
        f"Scores higher for steady high-cadence tracks (~140–185 BPM) with consistent beat intervals ({rhythm.stability_label}).",
    )

    # 3. Travel
    travel_tempo = 1.0 if 90 <= bpm <= 135 else 0.45
    travel_sc = 0.35 * travel_tempo + 0.25 * min(1.0, (happy_m + energetic_m) * 2.2 + 0.3) + 0.20 * min(1.0, pop_rock_g * 2.0 + bollywood_g * 2.0) + 0.20 * min(1.0, rms / 0.20)
    add_item(
        "Travel",
        travel_sc,
        [f"BPM={bpm:.1f}" if has_pulse else "Free tempo", f"Centroid={centroid:.0f} Hz"],
        "Combines moderate-to-upbeat pacing, bright timbre, and pop/rock/Bollywood energy.",
    )

    # 4. Study
    low_onset = max(0.0, 1.0 - min(1.0, onset_mean / 2.5))
    calm_factor = min(1.0, calm_m * 2.5 + classical_g * 1.5 + acoustic_i * 1.2)
    study_sc = 0.35 * low_onset + 0.30 * calm_factor + 0.20 * (1.0 if bpm <= 105 or not has_pulse else 0.35) + 0.15 * max(0.0, 1.0 - min(1.0, rms / 0.25))
    add_item(
        "Study",
        study_sc,
        [f"Onset={onset_mean:.2f}", f"RMS={rms:.3f}", f"Calm/Classical signals"],
        "Favors lower transient sharpness, moderate/gentle RMS loudness, and calm or acoustic/classical textures.",
    )

    # 5. Meditation
    med_sc = 0.35 * max(0.0, 1.0 - min(1.0, onset_mean / 1.8)) + 0.25 * (1.0 if not has_pulse or bpm < 85 else 0.2) + 0.25 * min(1.0, (calm_m + devotional_m) * 2.5) + 0.15 * max(0.0, 1.0 - min(1.0, centroid / 3500.0))
    add_item(
        "Meditation",
        med_sc,
        [f"Centroid={centroid:.0f} Hz", f"Onset={onset_mean:.2f}", f"Devotional/Calm cues"],
        "Favors soft spectral brightness, minimal percussive attacks, and calm or devotional/chant characteristics.",
    )

    # 6. Relaxation
    relax_sc = 0.35 * max(0.0, 1.0 - min(1.0, rms / 0.22)) + 0.30 * min(1.0, (calm_m + romantic_m) * 2.4 + acoustic_i * 1.2) + 0.20 * (1.0 if bpm <= 100 or not has_pulse else 0.3) + 0.15 * low_onset
    add_item(
        "Relaxation",
        relax_sc,
        [f"RMS={rms:.3f}", f"BPM={bpm:.1f}" if has_pulse else "Free tempo"],
        "Reflects softer loudness dynamics, gentle tempo, and calm/acoustic instrumentation.",
    )

    # 7. Celebration
    celeb_sc = 0.35 * (1.0 if 105 <= bpm <= 145 else 0.4) + 0.30 * min(1.0, (happy_m + energetic_m) * 2.5) + 0.20 * min(1.0, (bollywood_g + pop_rock_g + edm_g) * 2.0 + drums_i) + 0.15 * energy_norm
    add_item(
        "Celebration",
        celeb_sc,
        [f"BPM={bpm:.1f}" if has_pulse else "Free tempo", f"Bass={bass_pct:.1f}%"],
        "Weighted toward upbeat rhythmic pulse, dance/pop/Bollywood energy, and bright celebratory dynamics.",
    )

    # 8. Wedding videos
    wed_sc = 0.35 * min(1.0, (happy_m + romantic_m + bollywood_g) * 2.5) + 0.25 * min(1.0, (acoustic_i + drums_i) * 1.8) + 0.20 * (1.0 if 80 <= bpm <= 135 else 0.45) + 0.20 * min(1.0, dyn_range / 18.0)
    add_item(
        "Wedding videos",
        wed_sc,
        [f"DynamicRange={dyn_range:.1f} dB", f"Romantic/Happy/Bollywood cues"],
        "Balances expressive melodic/romantic character, clean dynamic range, and ceremonial or celebratory pacing.",
    )

    # 9. Gaming
    game_sc = 0.35 * min(1.0, (edm_g + energetic_m + mysterious_m) * 2.2) + 0.25 * energy_norm + 0.20 * (1.0 if 110 <= bpm <= 170 else 0.4) + 0.20 * min(1.0, bass_pct / 45.0)
    add_item(
        "Gaming",
        game_sc,
        [f"Bass={bass_pct:.1f}%", f"EDM/Synth/Energetic cues"],
        "Combines electronic/synth energy, bass presence, and high-momentum pacing.",
    )

    # 10. Cinematic content
    cine_sc = 0.35 * min(1.0, dyn_range / 20.0) + 0.30 * min(1.0, (classical_g + mysterious_m + acoustic_i) * 2.0) + 0.20 * min(1.0, genre_scores.get("Blues", 0.0) + genre_scores.get("Jazz", 0.0) + 0.3) + 0.15 * min(1.0, centroid / 4000.0)
    add_item(
        "Cinematic content",
        cine_sc,
        [f"DynamicRange={dyn_range:.1f} dB", f"Classical/Strings/Mood cues"],
        "Favors wider dynamic range, orchestral/acoustic textures, and dramatic or atmospheric mood cues.",
    )

    # 11. Social media videos
    social_sc = 0.35 * min(1.0, onset_mean / 1.8) + 0.25 * (1.0 if 95 <= bpm <= 140 else 0.45) + 0.20 * energy_norm + 0.20 * min(1.0, (pop_rock_g + edm_g + bollywood_g + happy_m) * 2.0)
    add_item(
        "Social media videos",
        social_sc,
        [f"Onset={onset_mean:.2f}", f"BPM={bpm:.1f}" if has_pulse else "Free tempo"],
        "Scores punchy transient hooks, clear rhythmic beats, and accessible contemporary energy.",
    )

    # 12. Quiet listening
    quiet_sc = 0.35 * max(0.0, 1.0 - min(1.0, rms / 0.18)) + 0.30 * min(1.0, (calm_m + acoustic_i + classical_g) * 2.2) + 0.20 * low_onset + 0.15 * (0.2 if quality.clipping_detected else 1.0)
    add_item(
        "Quiet listening",
        quiet_sc,
        [f"RMS={rms:.3f}", f"Clipping={quality.clipping_detected}"],
        "Favors unclipped, gentle-loudness recordings with acoustic, classical, or reflective character.",
    )

    items.sort(key=lambda it: it.suitability_score, reverse=True)
    return RecommendationResult(
        status=ModuleStatus.COMPLETED,
        display_status="Completed",
        recommendations=items,
        limitations=[
            "Scores are deterministic feature-fusion heuristics (0.0–1.0), NOT calibrated AI probabilities.",
            "Recommendations reflect acoustic/tag suitability only and never guarantee emotional, psychological, or medical outcomes.",
        ],
    )


def run_recommendations(*args, **kwargs) -> RecommendationResult:
    if "signal" not in kwargs and not args:
        return RecommendationResult(
            status=ModuleStatus.NOT_CONFIGURED,
            display_status="No audio analysis provided",
        )
    return generate_recommendations(*args, **kwargs)


def generate_wellness_context_suitability(
    signal: SignalAnalysisResult,
    rhythm: RhythmAnalysisResult,
    quality: QualityAnalysisResult,
    mood: Optional[MoodAnalysisResult] = None,
    genre: Optional[GenreAnalysisResult] = None,
    instruments: Optional[InstrumentAnalysisResult] = None,
    vocal: Optional[VocalIntelligenceResult] = None,
    raag: Optional[RaagIntelligenceResult] = None,
    sentiment: Optional[LyricalSentimentResult] = None,
    themes: Optional[LyricalThemeResult] = None,
    preferences: Optional[UserListeningPreferences] = None,
) -> list[WellnessContextItem]:
    """Compute explainable, uncalibrated listening-context heuristics extending general recommendations.

    Uses only actually computed module outputs. Never claims medical efficacy or universal effect.
    """
    if signal.rms_peak < 1e-5:
        return []

    bpm = float(rhythm.bpm or 0.0)
    has_pulse = rhythm.bpm is not None and rhythm.status == ModuleStatus.COMPLETED
    rms = float(signal.rms_mean)
    centroid = float(signal.spectral_centroid_mean_hz)
    onset_mean = float(rhythm.onset_strength_mean)
    dyn_range = float(quality.dynamic_range_db)
    low_onset = max(0.0, 1.0 - min(1.0, onset_mean / 2.2))
    gentle_loudness = max(0.0, 1.0 - min(1.0, rms / 0.20))
    energy_norm = min(1.0, rms / 0.22)

    mood_scores = mood.scores if (mood and mood.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}) else {}
    genre_scores = genre.scores if (genre and genre.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}) else {}
    inst_scores = instruments.scores if (instruments and instruments.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}) else {}

    calm_m = max(mood_scores.get("Calm", 0.0), mood_scores.get("Peaceful", 0.0))
    dev_m = mood_scores.get("Devotional", 0.0)
    happy_m = mood_scores.get("Happy", 0.0)
    energetic_m = max(mood_scores.get("Energetic", 0.0), mood_scores.get("Motivational", 0.0))
    classical_g = max(genre_scores.get("Classical", 0.0), genre_scores.get("Carnatic", 0.0), genre_scores.get("Hindustani", 0.0))
    acoustic_i = max(inst_scores.get("Piano", 0.0), inst_scores.get("Flute", 0.0), inst_scores.get("Sitar", 0.0), inst_scores.get("Violin", 0.0))

    # Determine instrumental vs vocal cue solely from computed modules
    is_instrumental_hint = False
    if genre_scores.get("Instrumental", 0.0) >= 0.25:
        is_instrumental_hint = True
    elif vocal and vocal.status in {ModuleStatus.COMPLETED, ModuleStatus.PARTIAL}:
        is_instrumental_hint = vocal.vocal_activity_ratio < 0.15

    use_lyrics = preferences.use_lyrics_influence if preferences else True
    theme_names = {t.theme for t in themes.themes} if (use_lyrics and themes and themes.status == ModuleStatus.COMPLETED) else set()
    sent_lbl = sentiment.overall_label if (use_lyrics and sentiment and sentiment.status == ModuleStatus.COMPLETED) else None

    slow_tempo = 1.0 if (not has_pulse or bpm <= 85.0) else (0.65 if bpm <= 105.0 else 0.20)
    mod_tempo = 1.0 if (not has_pulse or 80.0 <= bpm <= 120.0) else 0.40
    fast_tempo = 1.0 if (has_pulse and 118.0 <= bpm <= 175.0) else (0.55 if (has_pulse and bpm >= 100.0) else 0.15)
    low_centroid = max(0.0, 1.0 - min(1.0, centroid / 3500.0))

    specs: list[tuple[str, float, list[str], str, list[str]]] = [
        (
            "Relaxation",
            0.35 * gentle_loudness + 0.25 * low_onset + 0.25 * slow_tempo + 0.15 * min(1.0, calm_m * 2.4 + acoustic_i),
            [f"RMS={rms:.3f}", f"BPM={bpm:.1f}" if has_pulse else "Free/low pulse", f"Onset={onset_mean:.2f}"],
            "Lower RMS energy, softer transient onsets, and slower pacing contribute to a relaxation-context heuristic.",
            ["R01", "R03", "R09", "R10"],
        ),
        (
            "Meditation",
            0.35 * low_onset + 0.30 * (1.0 if not has_pulse or bpm < 80.0 else 0.25) + 0.20 * low_centroid + 0.15 * min(1.0, (calm_m + dev_m) * 2.2 + (0.4 if "Devotion" in theme_names or "Spirituality" in theme_names else 0.0)),
            [f"Centroid={centroid:.0f} Hz", f"Onset={onset_mean:.2f}", "Minimal beat drive" if not has_pulse or bpm < 80 else f"BPM={bpm:.1f}"],
            "Minimal percussive transients, subdued high-frequency brightness, and calm or devotional cues elevate meditation suitability.",
            ["R08", "R10"],
        ),
        (
            "Sleep preparation",
            0.35 * gentle_loudness + 0.30 * low_onset + 0.20 * (1.0 if not has_pulse or bpm <= 80.0 else 0.15) + 0.15 * (0.2 if quality.clipping_detected else min(1.0, calm_m * 2.0 + low_centroid * 0.6)),
            [f"RMS={rms:.3f}", f"DR={dyn_range:.1f} dB", f"Clipping={quality.clipping_detected}"],
            "Unclipped, quiet dynamic profile with minimal percussive attacks aligns with gentle evening wind-down preferences.",
            ["R04"],
        ),
        (
            "Study",
            0.35 * low_onset + 0.25 * (1.0 if is_instrumental_hint else 0.45) + 0.20 * gentle_loudness + 0.20 * mod_tempo,
            [f"Instrumental hint={is_instrumental_hint}", f"Onset={onset_mean:.2f}", f"BPM={bpm:.1f}" if has_pulse else "Free tempo"],
            "Instrumental textures and low transient distraction often support study preferences; background music remains task-dependent.",
            ["R15", "R16", "R17"],
        ),
        (
            "Concentration",
            0.35 * (1.0 if is_instrumental_hint else 0.40) + 0.30 * low_onset + 0.20 * low_centroid + 0.15 * min(1.0, classical_g * 1.8 + acoustic_i),
            [f"Instrumental hint={is_instrumental_hint}", f"Centroid={centroid:.0f} Hz"],
            "Low vocal distraction and steady spectral balance may suit focused listening tasks for listeners who prefer background sound.",
            ["R15", "R16", "R17"],
        ),
        (
            "Work",
            0.30 * mod_tempo + 0.25 * (1.0 if is_instrumental_hint else 0.55) + 0.25 * low_onset + 0.20 * (0.85 if not quality.clipping_detected else 0.3),
            [f"BPM={bpm:.1f}" if has_pulse else "Unpulsed", f"Instrumental hint={is_instrumental_hint}"],
            "Moderate pacing without harsh clipping supports routine desk/work listening; deep verbal reading may still favor silence.",
            ["R15", "R16", "R17"],
        ),
        (
            "Exercise",
            0.45 * fast_tempo + 0.25 * energy_norm + 0.15 * min(1.0, onset_mean / 2.0) + 0.15 * min(1.0, energetic_m * 2.2),
            [f"BPM={bpm:.1f}" if has_pulse else "No pulse", f"RMS={rms:.3f}", f"Onset={onset_mean:.2f}"],
            "Faster cadence (>=118 BPM), higher RMS intensity, and strong rhythmic attacks contribute to higher exercise suitability.",
            ["R07"],
        ),
        (
            "Motivation",
            0.35 * energy_norm + 0.25 * fast_tempo + 0.20 * min(1.0, (energetic_m + happy_m) * 2.2) + 0.20 * (0.9 if ("Motivation" in theme_names or "Hope" in theme_names or sent_lbl == "Positive") else 0.35),
            [f"RMS={rms:.3f}", f"Lyrical sentiment={sent_lbl or 'N/A'}"],
            "Combines energetic acoustic drive with uplifting or motivational lyrical cues where transcribed.",
            ["R07"],
        ),
        (
            "Yoga",
            0.35 * slow_tempo + 0.30 * low_onset + 0.20 * gentle_loudness + 0.15 * min(1.0, (calm_m + dev_m + classical_g) * 1.8 + acoustic_i * 0.8),
            [f"BPM={bpm:.1f}" if has_pulse else "Free tempo", f"Centroid={centroid:.0f} Hz"],
            "Measured slow-to-gentle pacing and smooth acoustic envelopes align with breath-paced movement/yoga sessions.",
            ["R08", "R10"],
        ),
        (
            "Leisure",
            0.35 * mod_tempo + 0.25 * (0.9 if not quality.clipping_detected else 0.35) + 0.20 * min(1.0, (happy_m + calm_m) * 2.0 + 0.25) + 0.20 * min(1.0, dyn_range / 18.0),
            [f"DR={dyn_range:.1f} dB", f"BPM={bpm:.1f}" if has_pulse else "Free tempo"],
            "Clean dynamic range and accessible moderate pacing support casual everyday leisure listening.",
            ["R03", "R18"],
        ),
        (
            "Devotional listening",
            0.30 * min(1.0, dev_m * 2.5 + (0.65 if ("Devotion" in theme_names or "Spirituality" in theme_names) else 0.0)) + 0.25 * (0.9 if (raag and raag.primary_candidate is not None) else 0.2) + 0.25 * low_onset + 0.20 * slow_tempo,
            [f"Raag candidate={'Yes' if (raag and raag.primary_candidate) else 'No'}", f"Themes={','.join(sorted(theme_names)) or 'None'}"],
            "Weighted toward devotional/spiritual lyrical cues, traditional Raag melodic structure, and gentle acoustic pacing.",
            ["R08", "R10"],
        ),
        (
            "Personal reflection",
            0.30 * low_onset + 0.25 * gentle_loudness + 0.25 * min(1.0, dyn_range / 18.0) + 0.20 * (0.9 if ("Personal reflection" in theme_names or "Sadness" in theme_names or "Nostalgia" in theme_names or sent_lbl in {"Mixed", "Negative"}) else 0.35),
            [f"DR={dyn_range:.1f} dB", f"Lyrical sentiment={sent_lbl or 'N/A'}"],
            "Expressive dynamics and reflective, nostalgic, or bittersweet lyrical themes suit quiet personal reflection.",
            ["R03", "R18"],
        ),
    ]

    results: list[WellnessContextItem] = []
    for ctx_name, raw_sc, sigs, rationale, ref_ids in specs:
        sc = _clamp01(raw_sc)
        if preferences and preferences.preferred_context == ctx_name:
            sc = _clamp01(sc * 0.92 + 0.08)
        results.append(
            WellnessContextItem(
                context=ctx_name,
                suitability_score=sc,
                rationale=rationale,
                supporting_signals=sigs,
                research_reference_ids=ref_ids,
            )
        )
    results.sort(key=lambda item: item.suitability_score, reverse=True)
    return results
