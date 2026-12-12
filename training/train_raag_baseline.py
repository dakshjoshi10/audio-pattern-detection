"""Reproducible CPU-compatible baseline Raag classifier training script (RandomForest / SVM / HistGB)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from engines.raag_features import FEATURE_NAMES


def train_baseline_classifier(
    features_csv: Path,
    model_out_dir: Path,
    tradition: str = "Hindustani",
    model_type: str = "random_forest",
    seed: int = 42,
) -> Path:
    """Train a class-balanced CPU baseline classifier on a single tradition's tonic-normalized features."""
    df = pd.read_csv(features_csv)
    df = df[df["tradition"] == tradition].reset_index(drop=True)
    train_df = df[df["split"] == "train"]
    if train_df.empty:
        raise ValueError(f"No training rows found for tradition='{tradition}'.")

    X_train = train_df[FEATURE_NAMES].values.astype(np.float32)
    y_train = train_df["raag_id"].values

    if model_type == "svm_rbf":
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed)),
            ]
        )
    elif model_type == "hist_gb":
        clf = HistGradientBoostingClassifier(random_state=seed, max_depth=6)
    else:
        clf = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )

    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    train_sec = round(time.perf_counter() - t0, 3)

    model_out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_out_dir / f"raag_baseline_{tradition.lower()}_{model_type}.joblib"
    joblib.dump(clf, artifact_path)

    metadata = {
        "tradition": tradition,
        "model_type": model_type,
        "seed": seed,
        "feature_names": FEATURE_NAMES,
        "classes": sorted(np.unique(y_train).tolist()),
        "train_recordings": int(len(train_df)),
        "train_artists": int(train_df["artist_id"].nunique()),
        "training_duration_sec": train_sec,
    }
    (model_out_dir / f"raag_baseline_{tradition.lower()}_{model_type}_meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return artifact_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CPU baseline Raag classifier.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tradition", choices=["Hindustani", "Carnatic"], default="Hindustani")
    parser.add_argument("--model-type", choices=["random_forest", "svm_rbf", "hist_gb"], default="random_forest")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    p = train_baseline_classifier(args.features, args.out_dir, args.tradition, args.model_type, args.seed)
    print(f"Model saved to {p}")
