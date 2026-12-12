"""Application configuration, execution profiles, and conservative cloud/local limits."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


EXECUTION_PROFILES: dict[str, dict] = {
    "cloud_lightweight": {
        "label": "Lightweight Cloud Profile (CPU • AST Only • No Separation)",
        "use_clap": False,
        "use_source_separation": False,
        "use_lyrics_transcription": False,
        "whisper_model": "base",
        "use_translation": False,
        "use_sentiment": False,
        "chunk_sec": 10.0,
        "max_chunks": 6,
        "device": "cpu",
        "description": (
            "Single-model CPU inference via MIT AST (~330 MiB), sequential execution, "
            "source separation and heavy NLP disabled by default to conserve cloud RAM."
        ),
    },
    "local_advanced": {
        "label": "Advanced Local/Server Profile (AST + CLAP + Source Separation + Lyrics/NLP)",
        "use_clap": True,
        "use_source_separation": True,
        "use_lyrics_transcription": True,
        "whisper_model": "small",
        "use_translation": False,
        "use_sentiment": True,
        "chunk_sec": 5.0,
        "max_chunks": 18,
        "device": "auto",
        "description": (
            "Full local inference with MIT AST, LAION CLAP, opt-in HDemucs source separation, "
            "Faster-Whisper Small ASR, CT2 NLLB-200 translation, and XLM-RoBERTa sentiment "
            "(sequential heavy-model execution with controlled cleanup)."
        ),
    },
}


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration object shared across Streamlit and future Flask APIs."""

    app_name: str = os.getenv("APP_NAME", "Audio Pattern Detection")
    app_subtitle: str = "AI Music Intelligence & Wellness Platform"
    app_version: str = "0.8.0-phase8"
    app_env: str = os.getenv("APP_ENV", "development")
    app_mode: str = field(default_factory=lambda: os.getenv("APP_MODE", "standalone"))  # standalone | full_platform

    # Upload & signal limits (conservative cloud profile by default)
    max_upload_size_mb: int = _env_int("MAX_UPLOAD_SIZE_MB", 20)
    max_audio_duration_sec: int = _env_int("MAX_AUDIO_DURATION_SEC", 180)
    max_concurrent_jobs: int = _env_int("MAX_CONCURRENT_JOBS", 2)
    analysis_sample_rate: int = _env_int("ANALYSIS_SAMPLE_RATE", 22050)
    pyin_max_duration_sec: int = _env_int("PYIN_MAX_DURATION_SEC", 180)

    # Phase 3 AI Execution Profile & Model IDs
    execution_profile: str = os.getenv("EXECUTION_PROFILE", "cloud_lightweight")
    ast_model_id: str = os.getenv("AST_MODEL_ID", "MIT/ast-finetuned-audioset-10-10-0.4593")
    clap_model_id: str = os.getenv("CLAP_MODEL_ID", "laion/clap-htsat-unfused")
    ai_local_files_only: bool = _env_bool("AI_LOCAL_FILES_ONLY", False)

    # Phase 4 Source Separation & Vocal Analysis Settings
    separation_model_id: str = os.getenv(
        "SEPARATION_MODEL_ID", "torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS"
    )
    enable_source_separation: bool = _env_bool("ENABLE_SOURCE_SEPARATION", False)
    enable_vocal_analysis: bool = _env_bool("ENABLE_VOCAL_ANALYSIS", True)
    enable_autotune_evidence: bool = _env_bool("ENABLE_AUTOTUNE_EVIDENCE", True)
    max_separation_duration_sec: int = _env_int("MAX_SEPARATION_DURATION_SEC", 180)
    separation_chunk_sec: float = 10.0
    separation_overlap_sec: float = 1.0
    separation_device: str = os.getenv("SEPARATION_DEVICE", "cpu")
    vocal_segment_sec: float = 5.0

    # Phase 5 Raag Intelligence Settings
    enable_raag_analysis: bool = _env_bool("ENABLE_RAAG_ANALYSIS", True)
    raag_segment_sec: float = 20.0
    raag_hop_sec: float = 10.0
    raag_min_segment_sec: float = 15.0

    # Phase 6 Multilingual Lyrics, Language Detection, Translation & Sentiment
    enable_lyrics_transcription: bool = _env_bool("ENABLE_LYRICS_TRANSCRIPTION", False)
    whisper_model_id: str = os.getenv("WHISPER_MODEL_ID", "small")
    whisper_gujarati_model_id: str = os.getenv("WHISPER_GUJARATI_MODEL_ID", "ukta-app/whisper-gujarati-ct2")
    whisper_compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    translation_model_id: str = os.getenv("TRANSLATION_MODEL_ID", "JustFrederik/nllb-200-distilled-600M-ct2-int8")
    allow_noncommercial_models: bool = _env_bool("ALLOW_NONCOMMERCIAL_MODELS", True)
    sentiment_model_id: str = os.getenv("SENTIMENT_MODEL_ID", "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual")
    enable_lyrical_sentiment: bool = _env_bool("ENABLE_LYRICAL_SENTIMENT", True)
    enable_lyrical_themes: bool = _env_bool("ENABLE_LYRICAL_THEMES", True)

    # Phase 7 Music & Wellness Research Intelligence
    enable_wellness_intelligence: bool = _env_bool("ENABLE_WELLNESS_INTELLIGENCE", True)

    # Default Phase 3 Module Toggles
    enable_mood: bool = _env_bool("ENABLE_MOOD_AI", True)
    enable_genre: bool = _env_bool("ENABLE_GENRE_AI", True)
    enable_instruments: bool = _env_bool("ENABLE_INSTRUMENTS_AI", True)
    enable_embeddings: bool = _env_bool("ENABLE_EMBEDDINGS_AI", True)
    enable_recommendations: bool = _env_bool("ENABLE_RECOMMENDATIONS", True)

    # Storage & privacy
    temp_session_ttl_sec: int = _env_int("TEMP_SESSION_TTL_SEC", 3600)
    allow_external_apis: bool = _env_bool("ALLOW_EXTERNAL_APIS", False)

    # Phase 8 Full-Platform Infrastructure (Flask, PostgreSQL, Redis, Celery, Private Storage)
    flask_port: int = field(default_factory=lambda: _env_int("FLASK_PORT", 5001))
    api_base_url: str = field(default_factory=lambda: os.getenv("API_BASE_URL", "http://127.0.0.1:5001"))
    cors_origins: str = field(default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"))
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"))
    celery_broker_url: str = field(
        default_factory=lambda: os.getenv("CELERY_BROKER_URL", os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"))
    )
    celery_result_backend: str = field(default_factory=lambda: os.getenv("CELERY_RESULT_BACKEND", "redis://127.0.0.1:6379/1"))
    secret_key: str = field(default_factory=lambda: os.getenv("SECRET_KEY", ""))
    jwt_secret_key: str = field(default_factory=lambda: os.getenv("JWT_SECRET_KEY", os.getenv("SECRET_KEY", "")))
    access_token_ttl_sec: int = field(default_factory=lambda: _env_int("ACCESS_TOKEN_TTL_SEC", 900))
    refresh_token_ttl_sec: int = field(default_factory=lambda: _env_int("REFRESH_TOKEN_TTL_SEC", 604800))
    login_rate_limit_max: int = field(default_factory=lambda: _env_int("LOGIN_RATE_LIMIT_MAX", 8))
    login_rate_limit_window_sec: int = field(default_factory=lambda: _env_int("LOGIN_RATE_LIMIT_WINDOW_SEC", 300))
    storage_backend: str = field(default_factory=lambda: os.getenv("STORAGE_BACKEND", "local"))
    private_storage_root: Path = field(
        default_factory=lambda: Path(os.getenv("PRIVATE_STORAGE_ROOT", str(BASE_DIR / "data" / "private_storage")))
    )
    user_storage_quota_mb: int = field(default_factory=lambda: _env_int("USER_STORAGE_QUOTA_MB", 500))
    max_batch_files: int = field(default_factory=lambda: _env_int("MAX_BATCH_FILES", 10))
    worker_isolate_heavy_models: bool = field(default_factory=lambda: _env_bool("WORKER_ISOLATE_HEAVY_MODELS", True))

    # Formats & Languages
    supported_formats: tuple[str, ...] = ("wav", "mp3", "flac", "m4a")
    default_ui_language: str = os.getenv("DEFAULT_UI_LANGUAGE", "en")
    supported_ui_languages: tuple[str, ...] = ("en", "hi", "gu")
    planned_ui_languages: tuple[str, ...] = (
        "pa", "mr", "bn", "ta", "te", "kn", "ml", "ur", "sa"
    )

    # Paths
    base_dir: Path = BASE_DIR
    locales_dir: Path = field(default_factory=lambda: BASE_DIR / "locales")
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    temp_storage_root: Path = field(
        default_factory=lambda: BASE_DIR / "tmp" / "sessions"
    )

    @property
    def is_full_platform(self) -> bool:
        return self.app_mode.strip().lower() == "full_platform"

    @property
    def user_storage_quota_bytes(self) -> int:
        return self.user_storage_quota_mb * 1024 * 1024

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def profile_settings(self) -> dict:
        return EXECUTION_PROFILES.get(
            self.execution_profile, EXECUTION_PROFILES["cloud_lightweight"]
        )


def get_config() -> AppConfig:
    """Return current application configuration."""
    return AppConfig()
