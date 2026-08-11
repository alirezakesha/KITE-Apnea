"""Patient-level stratified classification helpers."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PATIENT_ID_RE = re.compile(r"^((?:EQ_OSA|VS_OSA)_\d+|\d+_DSCF\d+)")

# OSA-relevant acoustic features (exclude amplitude/loudness artifacts).
OSA_FEATURE_PATTERNS = (
    r"^mfcc_\d+$",
    r"^dmfcc_\d+$",
    r"^ddmfcc_\d+$",
    r"^spec_centroid$",
    r"^spec_bandwith$",
    r"^spec_flatness$",
    r"^spec_rolloff$",
    r"^spec_contrast\d+$",
    r"^bandPow.+$",
    r"^PXX_skew$",
    r"^PXX_shEnt$",
    r"^PXX_logEnt$",
    r"^PXX_range$",
)

EXCLUDED_AMPLITUDE_FEATURES = {
    "mean",
    "var",
    "skew",
    "kurt",
    "range",
    "diff_SMA",
}


def select_osa_features(X: pd.DataFrame) -> pd.DataFrame:
    """Keep spectral/MFCC features likely useful for OSA; drop amplitude stats."""
    keep: list[str] = []
    for col in X.columns:
        if col in EXCLUDED_AMPLITUDE_FEATURES:
            continue
        if any(re.match(pat, col) for pat in OSA_FEATURE_PATTERNS):
            keep.append(col)
    if not keep:
        raise ValueError("No OSA-relevant features found in X")
    return X[keep].copy()


def extract_patient_id(wav_name: str) -> str:
    """
    Parse patient ID from wav_name.

    Supported patterns:
    - ``VS_OSA_XXX_...``
    - ``EQ_OSA_XXX_...``
    - ``XX_DSCFXXX_...``
    """
    match = PATIENT_ID_RE.match(str(wav_name))
    if not match:
        raise ValueError(f"Could not parse patient_id from wav_name={wav_name!r}")
    return match.group(1)


def load_xy(
    x_csv: str | Path = "results/tables/acoustic_features_X.csv",
    y_csv: str | Path = "results/tables/acoustic_features_Y.csv",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load features/labels and attach patient_id."""
    x_df = pd.read_csv(x_csv)
    y_df = pd.read_csv(y_csv)

    if "wav_name" not in x_df.columns or "wav_name" not in y_df.columns:
        raise ValueError("Both X and Y CSVs must contain wav_name")

    merged = x_df.merge(y_df, on="wav_name", how="inner", suffixes=("", "_y"))
    merged["patient_id"] = merged["wav_name"].map(extract_patient_id)

    feature_cols = [c for c in x_df.columns if c != "wav_name"]
    X = merged[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = merged["y"].astype(int)
    meta = merged[
        ["wav_name", "patient_id", "y", "y_name", "condition", "severity", "token"]
    ].copy()
    return X, y, meta


def patient_table(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per patient with majority/unique label."""
    rows = []
    for pid, g in meta.groupby("patient_id"):
        labels = g["y"].unique()
        if len(labels) != 1:
            raise ValueError(f"Patient {pid} has mixed labels: {labels}")
        rows.append(
            {
                "patient_id": pid,
                "y": int(labels[0]),
                "y_name": g["y_name"].iloc[0],
                "n_segments": len(g),
                "condition": ",".join(sorted(g["condition"].unique())),
            }
        )
    return pd.DataFrame(rows).sort_values(["y", "patient_id"]).reset_index(drop=True)


def stratified_patient_split(
    meta: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split segment indices by patient, stratified on patient OSA label.

    Returns boolean masks over segment rows: train_mask, test_mask.
    """
    patients = patient_table(meta)
    train_patients, test_patients = train_test_split(
        patients["patient_id"],
        test_size=test_size,
        stratify=patients["y"],
        random_state=random_state,
    )
    train_set = set(train_patients)
    test_set = set(test_patients)
    train_mask = meta["patient_id"].isin(train_set).to_numpy()
    test_mask = meta["patient_id"].isin(test_set).to_numpy()
    return train_mask, test_mask


def make_model(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: dict[int, str] | None = None,
) -> dict:
    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
    target_names = None
    if label_names is not None:
        target_names = [label_names.get(i, str(i)) for i in labels]

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
        "target_names": target_names,
        "classification_report": report,
    }


def run_holdout_classification(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
) -> dict:
    train_mask, test_mask = stratified_patient_split(
        meta, test_size=test_size, random_state=random_state
    )
    X_train, X_test = X.loc[train_mask], X.loc[test_mask]
    y_train, y_test = y.loc[train_mask], y.loc[test_mask]

    model = make_model(random_state=random_state)
    model.fit(X_train.fillna(0.0), y_train)
    y_pred = model.predict(X_test.fillna(0.0))

    label_names = (
        meta.drop_duplicates("y").set_index("y")["y_name"].astype(str).to_dict()
    )
    metrics = evaluate_predictions(y_test.to_numpy(), y_pred, label_names=label_names)

    pred_df = meta.loc[test_mask].copy()
    pred_df["y_pred"] = y_pred
    pred_df["y_pred_name"] = pred_df["y_pred"].map(label_names)

    return {
        "model": model,
        "metrics": metrics,
        "train_patients": sorted(meta.loc[train_mask, "patient_id"].unique()),
        "test_patients": sorted(meta.loc[test_mask, "patient_id"].unique()),
        "n_train_segments": int(train_mask.sum()),
        "n_test_segments": int(test_mask.sum()),
        "predictions": pred_df,
    }


def run_grouped_cv(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    n_splits: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """Patient-grouped stratified CV (no patient appears in both folds)."""
    groups = meta["patient_id"]
    # n_splits cannot exceed the smallest class patient count
    patients = patient_table(meta)
    min_class_n = int(patients.groupby("y").size().min())
    n_splits = max(2, min(n_splits, min_class_n))

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    rows = []
    label_names = (
        meta.drop_duplicates("y").set_index("y")["y_name"].astype(str).to_dict()
    )

    for fold, (train_idx, test_idx) in enumerate(
        sgkf.split(X, y, groups=groups), start=1
    ):
        model = make_model(random_state=random_state + fold)
        model.fit(X.iloc[train_idx].fillna(0.0), y.iloc[train_idx])
        y_pred = model.predict(X.iloc[test_idx].fillna(0.0))
        metrics = evaluate_predictions(
            y.iloc[test_idx].to_numpy(), y_pred, label_names=label_names
        )
        rows.append(
            {
                "fold": fold,
                "n_train_segments": len(train_idx),
                "n_test_segments": len(test_idx),
                "n_test_patients": meta.iloc[test_idx]["patient_id"].nunique(),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
            }
        )
    return pd.DataFrame(rows)
