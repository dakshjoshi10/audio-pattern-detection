-- PostgreSQL logical schema matching Section 10 of Audio Pattern Detection Design Specification
-- Intended for Phase 3+ production migration (Phase 1 & 2 uses isolated session storage).

CREATE TABLE IF NOT EXISTS users (
    user_id UUID PRIMARY KEY,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role VARCHAR(32) NOT NULL DEFAULT 'listener',
    preferred_ui_language VARCHAR(8) NOT NULL DEFAULT 'en',
    status VARCHAR(32) NOT NULL DEFAULT 'active',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS songs (
    song_id UUID PRIMARY KEY,
    owner_id UUID REFERENCES users(user_id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    storage_key TEXT NOT NULL,
    duration_sec DOUBLE PRECISION NOT NULL,
    format VARCHAR(16) NOT NULL,
    upload_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    retention_state VARCHAR(32) NOT NULL DEFAULT 'active'
);

CREATE TABLE IF NOT EXISTS audio_metadata (
    song_id UUID PRIMARY KEY REFERENCES songs(song_id) ON DELETE CASCADE,
    sample_rate INTEGER NOT NULL,
    channels INTEGER NOT NULL,
    bit_depth INTEGER,
    file_size_bytes BIGINT NOT NULL,
    codec VARCHAR(64),
    sha256 CHAR(64) NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_jobs (
    job_id UUID PRIMARY KEY,
    song_id UUID NOT NULL REFERENCES songs(song_id) ON DELETE CASCADE,
    status VARCHAR(32) NOT NULL,
    requested_modules JSONB NOT NULL DEFAULT '[]'::jsonb,
    progress_pct SMALLINT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    error_code VARCHAR(64)
);

CREATE TABLE IF NOT EXISTS audio_features (
    feature_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    song_id UUID NOT NULL REFERENCES songs(song_id) ON DELETE CASCADE,
    bpm DOUBLE PRECISION,
    estimated_key VARCHAR(64),
    key_ambiguity BOOLEAN,
    rms_mean DOUBLE PRECISION,
    spectral_centroid_mean_hz DOUBLE PRECISION,
    spectral_bandwidth_mean_hz DOUBLE PRECISION,
    spectral_rolloff_mean_hz DOUBLE PRECISION,
    zcr_mean DOUBLE PRECISION,
    lufs_integrated DOUBLE PRECISION,
    technical_quality_index DOUBLE PRECISION,
    raw_summary JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS model_registry (
    model_id UUID PRIMARY KEY,
    model_name VARCHAR(128) NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    checksum VARCHAR(128),
    training_data_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
    deployment_status VARCHAR(32) NOT NULL DEFAULT 'planned',
    UNIQUE (model_name, model_version)
);

CREATE TABLE IF NOT EXISTS mood_predictions (
    prediction_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    labels JSONB NOT NULL,
    scores JSONB NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    segment_timestamps JSONB
);

CREATE TABLE IF NOT EXISTS genre_predictions (
    prediction_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    labels JSONB NOT NULL,
    scores JSONB NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    segment_timestamps JSONB
);

CREATE TABLE IF NOT EXISTS instrument_predictions (
    prediction_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    labels JSONB NOT NULL,
    scores JSONB NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    segment_timestamps JSONB
);

CREATE TABLE IF NOT EXISTS vocal_analysis (
    vocal_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    vocal_activity_ratio DOUBLE PRECISION,
    pitch_summary JSONB,
    stem_storage_keys JSONB,
    quality_flags JSONB
);

CREATE TABLE IF NOT EXISTS autotune_analysis (
    autotune_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    evidence_category VARCHAR(64) NOT NULL,
    calibrated_score DOUBLE PRECISION,
    segment_indicators JSONB,
    limitations JSONB,
    model_version VARCHAR(64) NOT NULL
);

CREATE TABLE IF NOT EXISTS language_segments (
    segment_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    language_code VARCHAR(16) NOT NULL,
    start_sec DOUBLE PRECISION NOT NULL,
    end_sec DOUBLE PRECISION NOT NULL,
    confidence DOUBLE PRECISION,
    detection_method VARCHAR(64)
);

CREATE TABLE IF NOT EXISTS song_lyrics (
    lyrics_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    original_transcript TEXT,
    language_code VARCHAR(16),
    timestamps JSONB,
    translation JSONB,
    review_status VARCHAR(32) DEFAULT 'unreviewed'
);

CREATE TABLE IF NOT EXISTS raga_master (
    raga_id UUID PRIMARY KEY,
    canonical_name VARCHAR(128) NOT NULL,
    tradition VARCHAR(32) NOT NULL,
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    classification VARCHAR(128),
    source_metadata JSONB
);

CREATE TABLE IF NOT EXISTS raga_reference_patterns (
    pattern_id UUID PRIMARY KEY,
    raga_id UUID NOT NULL REFERENCES raga_master(raga_id) ON DELETE CASCADE,
    swara_patterns JSONB,
    aroha TEXT,
    avaroha TEXT,
    pakad TEXT,
    notation_convention VARCHAR(64)
);

CREATE TABLE IF NOT EXISTS raga_segments (
    segment_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    start_sec DOUBLE PRECISION NOT NULL,
    end_sec DOUBLE PRECISION NOT NULL,
    predicted_raga VARCHAR(128) NOT NULL,
    score DOUBLE PRECISION,
    tonic_hz DOUBLE PRECISION,
    evidence_fields JSONB
);

CREATE TABLE IF NOT EXISTS wellness_categories (
    category_id UUID PRIMARY KEY,
    category_name VARCHAR(128) NOT NULL,
    description TEXT NOT NULL,
    non_clinical_scope TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS wellness_research (
    research_id UUID PRIMARY KEY,
    study_citation TEXT NOT NULL,
    design VARCHAR(128),
    participants INTEGER,
    outcome TEXT,
    limitations TEXT,
    evidence_rating VARCHAR(64) NOT NULL
);

CREATE TABLE IF NOT EXISTS raga_wellness_mapping (
    mapping_id UUID PRIMARY KEY,
    raga_id UUID REFERENCES raga_master(raga_id) ON DELETE CASCADE,
    category_id UUID REFERENCES wellness_categories(category_id) ON DELETE CASCADE,
    research_id UUID REFERENCES wellness_research(research_id) ON DELETE SET NULL,
    evidence_label VARCHAR(64) NOT NULL,
    approved_wording TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    recommendation_type VARCHAR(64) NOT NULL,
    explanation TEXT NOT NULL,
    source_features JSONB,
    score DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS song_comparisons (
    comparison_id UUID PRIMARY KEY,
    song_ids JSONB NOT NULL,
    similarity_method VARCHAR(64) NOT NULL,
    score DOUBLE PRECISION,
    comparison_features JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS user_feedback (
    feedback_id UUID PRIMARY KEY,
    song_id UUID REFERENCES songs(song_id) ON DELETE CASCADE,
    user_id UUID REFERENCES users(user_id) ON DELETE SET NULL,
    consent_given BOOLEAN NOT NULL DEFAULT FALSE,
    listening_goal VARCHAR(128),
    subjective_notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS analysis_reports (
    report_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES analysis_jobs(job_id) ON DELETE CASCADE,
    file_key TEXT NOT NULL,
    format VARCHAR(16) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ
);
