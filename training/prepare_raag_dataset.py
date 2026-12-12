"""Reproducible dataset manifest validator, artist/recording-disjoint splitter, and tonic-normalized feature extractor.

Expected manifest CSV columns:
    recording_id, audio_path, raag_id, tradition, artist_id, tonic_hz (optional), license
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import GroupShuffleSplit

from core.preprocessing import prepare_analysis_mono
from core.schemas import ModuleStatus
from engines.melody_extraction import extract_predominant_melody
from engines.raag_features import FEATURE_NAMES, extract_raag_feature_vector
from engines.swara_analysis import analyze_swaras
from engines.tonic_estimation import estimate_tonic


def build_feature_table_from_manifest(
    manifest_csv: Path,
    output_dir: Path,
    seed: int = 42,
    test_size: float = 0.2,
    val_size: float = 0.15,
) -> Path:
    """Validate audio manifest, extract 41-dim tonic-normalized features, and create artist/recording-disjoint splits."""
    df = pd.read_csv(manifest_csv)
    required_cols = {"recording_id", "audio_path", "raag_id", "tradition", "artist_id"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    skipped: list[dict] = []

    for _, rec in df.iterrows():
        audio_p = Path(str(rec["audio_path"]))
        if not audio_p.exists():
            skipped.append({"recording_id": rec["recording_id"], "reason": "file_not_found"})
            continue

        try:
            samples, sr = sf.read(str(audio_p), dtype="float32", always_2d=False)
            y_mono, sr_a = prepare_analysis_mono(samples, orig_sr=sr, target_sr=22050)
            mel_res, raw_mel = extract_predominant_melody(y_mono, sr_a, source_mode="hpss_harmonic")
            if mel_res.status == ModuleStatus.UNABLE_TO_DETERMINE or not raw_mel:
                skipped.append({"recording_id": rec["recording_id"], "reason": "insufficient_melody"})
                continue

            manual_hz: Optional[float] = None
            if "tonic_hz" in rec and pd.notna(rec["tonic_hz"]) and float(rec["tonic_hz"]) > 0:
                manual_hz = float(rec["tonic_hz"])
            tonic_res = estimate_tonic(
                y_mono,
                sr_a,
                f0_hz=raw_mel["f0"],
                voiced_mask=raw_mel["voiced_mask"],
                manual_tonic_hz=manual_hz,
            )
            if tonic_res.estimated_tonic_hz is None:
                skipped.append({"recording_id": rec["recording_id"], "reason": "tonic_failed"})
                continue

            sw_res, raw_sw = analyze_swaras(raw_mel, tonic_hz=tonic_res.estimated_tonic_hz)
            if sw_res.status != ModuleStatus.COMPLETED:
                skipped.append({"recording_id": rec["recording_id"], "reason": "swara_failed"})
                continue

            feat_vec = extract_raag_feature_vector(sw_res, raw_sw)
            row = {
                "recording_id": str(rec["recording_id"]),
                "artist_id": str(rec["artist_id"]),
                "raag_id": str(rec["raag_id"]),
                "tradition": str(rec["tradition"]),
                "tonic_hz": float(tonic_res.estimated_tonic_hz),
            }
            for fname, val in zip(FEATURE_NAMES, feat_vec):
                row[fname] = float(val)
            rows.append(row)
        except Exception as exc:
            skipped.append({"recording_id": rec["recording_id"], "reason": str(exc)})

    feat_df = pd.DataFrame(rows)
    if feat_df.empty:
        raise RuntimeError("No valid recordings yielded melodic features.")

    # Artist-disjoint splits (prevents recording/excerpt/artist leakage)
    groups = feat_df["artist_id"].values
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(feat_df, feat_df["raag_id"], groups=groups))

    tv_df = feat_df.iloc[trainval_idx].reset_index(drop=True)
    rel_val = val_size / max(1e-6, 1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
    tr_idx, val_idx = next(gss_val.split(tv_df, tv_df["raag_id"], groups=tv_df["artist_id"].values))

    feat_df["split"] = "train"
    feat_df.loc[test_idx, "split"] = "test"
    val_rec_ids = set(tv_df.iloc[val_idx]["recording_id"])
    feat_df.loc[feat_df["recording_id"].isin(val_rec_ids), "split"] = "val"

    out_csv = output_dir / "raag_features.csv"
    feat_df.to_csv(out_csv, index=False)

    meta = {
        "seed": seed,
        "total_recordings": len(feat_df),
        "unique_artists": int(feat_df["artist_id"].nunique()),
        "unique_raags": int(feat_df["raag_id"].nunique()),
        "split_counts": feat_df["split"].value_counts().to_dict(),
        "skipped": skipped,
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare tonic-normalized Raag feature dataset.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = build_feature_table_from_manifest(args.manifest, args.output_dir, seed=args.seed)
    print(f"Prepared dataset saved to {out}")
