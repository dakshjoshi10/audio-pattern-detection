"""Isolated subprocess worker helper for heavy AI analysis so native allocator arenas (CTranslate2/PyTorch)
are completely reclaimed on subprocess exit rather than pinned inside long-lived Celery workers."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from core.config import get_config
from core.pipeline import AnalysisOptions, run_full_analysis_pipeline
from core.schemas import AudioMetadata
from core.storage import SessionStorageManager


def _execute_in_temp_storage(
    audio_path: Path,
    metadata: AudioMetadata,
    options: AnalysisOptions,
    stem_staging_dir: Path,
) -> tuple[str, dict[str, str]]:
    cfg = get_config()
    stem_staging_dir.mkdir(parents=True, exist_ok=True)
    storage = SessionStorageManager(session_id=f"worker_{metadata.song_id}", config=cfg)
    storage._session_dir = stem_staging_dir

    file_bytes = audio_path.read_bytes()
    report, temp_saved_audio = run_full_analysis_pipeline(
        file_bytes=file_bytes,
        original_filename=metadata.original_filename,
        storage=storage,
        title=metadata.title,
        rights_confirmed=metadata.rights_confirmed,
        config=cfg,
        options=options,
    )
    # Remove duplicate staged original file created by SessionStorageManager, keep only stems
    if temp_saved_audio.exists():
        temp_saved_audio.unlink(missing_ok=True)
    report.metadata = metadata

    stem_files = {}
    for s_name, s_info in report.source_separation.stems.items():
        cand = stem_staging_dir / s_info.stored_filename
        if cand.exists():
            stem_files[s_name] = str(cand)
    return report.model_dump_json(), stem_files


def run_pipeline_isolated(
    audio_path: Path,
    metadata: AudioMetadata,
    options: AnalysisOptions,
    stem_staging_dir: Path,
    use_subprocess: bool = True,
) -> tuple[str, dict[str, str]]:
    """Run analysis pipeline either in a clean child process or in-process."""
    if not use_subprocess:
        return _execute_in_temp_storage(audio_path, metadata, options, stem_staging_dir)

    import subprocess

    with tempfile.TemporaryDirectory() as td:
        req_file = Path(td) / "req.json"
        out_file = Path(td) / "out.json"
        req_file.write_text(
            json.dumps(
                {
                    "audio_path": str(audio_path),
                    "metadata": metadata.model_dump(mode="json"),
                    "options": options.__dict__,
                    "stem_staging_dir": str(stem_staging_dir),
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-m", "backend.worker_subprocess", str(req_file), str(out_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_file.exists():
            raise RuntimeError(f"Subprocess analysis failed (exit={proc.returncode}): {proc.stderr[-500:]}")
        res = json.loads(out_file.read_text(encoding="utf-8"))
        return res["report_json"], res["stem_files"]


def _cli() -> int:
    if len(sys.argv) != 3:
        return 2
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    report_json, stem_files = _execute_in_temp_storage(
        audio_path=Path(payload["audio_path"]),
        metadata=AudioMetadata.model_validate(payload["metadata"]),
        options=AnalysisOptions(**payload["options"]),
        stem_staging_dir=Path(payload["stem_staging_dir"]),
    )
    Path(sys.argv[2]).write_text(
        json.dumps({"report_json": report_json, "stem_files": stem_files}),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
