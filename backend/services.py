"""Framework-agnostic service facade wrapping core pipeline, Phase 4 vocal rerun, storage, similarity, and exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from core.config import AppConfig, get_config
from core.pipeline import (
    AnalysisOptions,
    run_full_analysis_pipeline,
    run_lyrical_nlp_on_existing_report,
    run_lyrics_pipeline_on_existing_report,
    run_raag_pipeline_on_existing_report,
    run_translation_on_existing_report,
    run_vocal_pipeline_on_existing_report,
    run_wellness_pipeline_on_existing_report,
)
from core.schemas import AnalysisReport, LibraryTrackRecommendation, UserListeningPreferences
from core.storage import SessionStorageManager
from engines.similarity_engine import compute_similarity_matrix
from engines.wellness_engine import recommend_from_library
from reports.exporters import (
    export_comparison_csv,
    export_lyrics_lrc,
    export_lyrics_plain_txt,
    export_lyrics_srt,
    export_lyrics_timestamped_txt,
    export_lyrics_vtt,
    export_report_csv,
    export_report_json,
)


class AudioIntelligenceService:
    """Shared application service suitable for Streamlit UI or Flask REST routes."""

    def __init__(self, session_id: str, config: Optional[AppConfig] = None) -> None:
        self.config = config or get_config()
        self.storage = SessionStorageManager(session_id=session_id, config=self.config)

    def analyze_upload(
        self,
        file_bytes: bytes,
        filename: str,
        title: Optional[str] = None,
        rights_confirmed: bool = False,
        options: Optional[AnalysisOptions] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> tuple[AnalysisReport, Path]:
        return run_full_analysis_pipeline(
            file_bytes=file_bytes,
            original_filename=filename,
            storage=self.storage,
            title=title,
            rights_confirmed=rights_confirmed,
            config=self.config,
            options=options,
            progress_cb=progress_cb,
        )

    def run_vocal_on_existing(
        self,
        report: AnalysisReport,
        audio_path: Path,
        options: Optional[AnalysisOptions] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> AnalysisReport:
        return run_vocal_pipeline_on_existing_report(
            report=report,
            audio_path=audio_path,
            storage=self.storage,
            config=self.config,
            options=options,
            progress_cb=progress_cb,
        )

    def run_raag_on_existing(
        self,
        report: AnalysisReport,
        audio_path: Path,
        options: Optional[AnalysisOptions] = None,
    ) -> AnalysisReport:
        return run_raag_pipeline_on_existing_report(
            report=report,
            audio_path=audio_path,
            storage=self.storage,
            config=self.config,
            options=options,
        )

    def run_lyrics_on_existing(
        self,
        report: AnalysisReport,
        audio_path: Path,
        options: Optional[AnalysisOptions] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> AnalysisReport:
        return run_lyrics_pipeline_on_existing_report(
            report=report,
            audio_path=audio_path,
            storage=self.storage,
            config=self.config,
            options=options,
            progress_cb=progress_cb,
        )

    def run_translation_on_existing(
        self,
        report: AnalysisReport,
        target_language: str = "en",
        source_language_override: str = "auto",
        local_files_only: Optional[bool] = None,
        unload_after: bool = False,
    ) -> AnalysisReport:
        return run_translation_on_existing_report(
            report=report,
            target_language=target_language,
            source_language_override=source_language_override,
            config=self.config,
            local_files_only=local_files_only,
            unload_after=unload_after,
        )

    def run_lyrical_nlp_on_existing(
        self,
        report: AnalysisReport,
        run_sentiment: bool = True,
        run_themes: bool = True,
        local_files_only: Optional[bool] = None,
        unload_after: bool = False,
    ) -> AnalysisReport:
        return run_lyrical_nlp_on_existing_report(
            report=report,
            config=self.config,
            run_sentiment=run_sentiment,
            run_themes=run_themes,
            local_files_only=local_files_only,
            unload_after=unload_after,
        )

    def run_wellness_on_existing(
        self,
        report: AnalysisReport,
        preferences: Optional[UserListeningPreferences] = None,
        enabled: bool = True,
    ) -> AnalysisReport:
        return run_wellness_pipeline_on_existing_report(
            report=report,
            preferences=preferences,
            config=self.config,
            enabled=enabled,
        )

    def recommend_library_tracks(
        self,
        reports: dict[str, AnalysisReport],
        target_context: str = "Relaxation",
        preferences: Optional[UserListeningPreferences] = None,
    ) -> list[LibraryTrackRecommendation]:
        return recommend_from_library(reports=reports, target_context=target_context, preferences=preferences)

    def delete_song_artifacts(self, stored_filename: str, song_id: Optional[str] = None) -> bool:
        return self.storage.delete_file(stored_filename, song_id=song_id)

    def compute_similarity(self, reports: list[AnalysisReport]) -> dict[str, Any]:
        return compute_similarity_matrix(reports)

    def export_json(self, report: AnalysisReport, include_arrays: bool = False) -> str:
        return export_report_json(report, include_arrays=include_arrays)

    def export_csv(self, report: AnalysisReport) -> str:
        return export_report_csv(report)

    def export_multi_csv(self, reports: list[AnalysisReport]) -> str:
        return export_comparison_csv(reports)

    def export_lyrics_txt(self, report: AnalysisReport, timestamped: bool = False) -> str:
        return export_lyrics_timestamped_txt(report) if timestamped else export_lyrics_plain_txt(report)

    def export_lyrics_srt(self, report: AnalysisReport) -> str:
        return export_lyrics_srt(report)

    def export_lyrics_vtt(self, report: AnalysisReport) -> str:
        return export_lyrics_vtt(report)

    def export_lyrics_lrc(self, report: AnalysisReport) -> str:
        return export_lyrics_lrc(report)
