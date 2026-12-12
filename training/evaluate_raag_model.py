"""Held-out evaluation script reporting Top-1, Top-3, Macro-F1, per-class P/R, and confusion matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from engines.raag_features import FEATURE_NAMES


def evaluate_raag_model(
    features_csv: Path,
    model_path: Path,
    tradition: str = "Hindustani",
    split: str = "test",
    reject_threshold: float = 0.35,
) -> dict:
    """Evaluate a trained baseline model on a held-out artist-disjoint split."""
    df = pd.read_csv(features_csv)
    eval_df = df[(df["tradition"] == tradition) & (df["split"] == split)]
    if eval_df.empty:
        raise ValueError(f"No rows for tradition='{tradition}', split='{split}'.")

    clf = joblib.load(model_path)
    X = eval_df[FEATURE_NAMES].values.astype(np.float32)
    y_true = eval_df["raag_id"].values
    classes = list(clf.classes_)

    probs = clf.predict_proba(X)
    y_pred = clf.predict(X)
    max_probs = np.max(probs, axis=1)
    rejected_mask = max_probs < reject_threshold

    top1 = float(np.mean(y_pred == y_true))
    k_val = min(3, len(classes))
    if k_val >= 2 and probs.ndim == 2 and probs.shape[1] == len(classes):
        top_k_idx = np.argsort(-probs, axis=1)[:, :k_val]
        cls_arr = np.asarray(classes)
        top3 = float(np.mean([y_true[i] in cls_arr[top_k_idx[i]] for i in range(len(y_true))]))
    else:
        top3 = top1
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    report = {
        "tradition": tradition,
        "split": split,
        "num_recordings": int(len(eval_df)),
        "num_artists": int(eval_df["artist_id"].nunique()),
        "num_classes": len(classes),
        "top1_accuracy": round(top1, 4),
        "top3_accuracy": round(top3, 4),
        "macro_f1": round(macro_f1, 4),
        "unknown_rejection_rate_below_thresh": round(float(np.mean(rejected_mask)), 4),
        "reject_threshold": reject_threshold,
        "per_class_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "labels": classes,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate held-out Raag classification performance.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tradition", choices=["Hindustani", "Carnatic"], default="Hindustani")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    res = evaluate_raag_model(args.features, args.model, tradition=args.tradition, split=args.split)
    print(json.dumps(res, indent=2))
