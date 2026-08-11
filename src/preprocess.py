"""Preprocess raw OSA speech data into patient-only segment databases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from .textgrid import patient_intervals, sanitize_token

OSA_LABEL_TO_Y = {
    "No sleep apnea": 0,
    "Mild & Moderate": 1,
    "Severe": 2,
}

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a")

DEFAULT_UMICH_META = (
    "data/raw/UMICH/DemographPlusAcousticFeaturesPlusScottIndices_UMich_Aug_7_2025.xlsx"
)

# Skip vendor-preprocessed segment folders under UMICH/MergedAudio/Processed.
_SKIP_DIR_NAMES = {"processed"}


def find_audio_for_textgrid(textgrid_path: Path) -> Path | None:
    for ext in AUDIO_EXTENSIONS:
        candidate = textgrid_path.with_suffix(ext)
        if candidate.exists():
            return candidate
    return None


def discover_textgrids(raw_root: str | Path) -> list[Path]:
    """Find TextGrids under ``raw_root``, skipping any ``Processed`` folders."""
    raw_root = Path(raw_root)
    return sorted(
        p
        for p in raw_root.rglob("*.TextGrid")
        if not any(part.lower() in _SKIP_DIR_NAMES for part in p.parts)
    )


def ahi_to_severity(ahi: float | int | None) -> str | None:
    """Map AHI to the repo's three OSA severity folders."""
    if ahi is None:
        return None
    try:
        value = float(ahi)
    except (TypeError, ValueError):
        return None
    if np.isnan(value):
        return None
    if value < 5:
        return "No sleep apnea"
    if value < 30:
        return "Mild & Moderate"
    return "Severe"


def load_umich_patient_meta(
    meta_xlsx: str | Path = DEFAULT_UMICH_META,
) -> pd.DataFrame:
    """
    Load per-recording UMICH metadata keyed by ``Video_File`` stem.

    Severity is derived from ``Apneas_Hypopneas_Total`` (AHI).
    """
    meta_xlsx = Path(meta_xlsx)
    if not meta_xlsx.exists():
        raise FileNotFoundError(f"UMICH metadata not found: {meta_xlsx}")

    raw = pd.read_excel(meta_xlsx)
    if "Video_File" not in raw.columns or "Apneas_Hypopneas_Total" not in raw.columns:
        raise ValueError(
            f"{meta_xlsx.name} must contain Video_File and Apneas_Hypopneas_Total"
        )

    keep = ["Video_File", "Apneas_Hypopneas_Total"]
    for optional in ("Status", "Age", "Sex", "BMI"):
        if optional in raw.columns:
            keep.append(optional)

    patients = (
        raw[keep]
        .dropna(subset=["Video_File"])
        .assign(Video_File=lambda d: d["Video_File"].astype(str).str.strip())
        .groupby("Video_File", as_index=False)
        .first()
    )
    patients["AHI"] = pd.to_numeric(patients["Apneas_Hypopneas_Total"], errors="coerce")
    patients["severity"] = patients["AHI"].map(ahi_to_severity)
    patients["y"] = patients["severity"].map(OSA_LABEL_TO_Y)
    return patients.set_index("Video_File")


def load_mono_audio(audio_path: Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load mono float audio. Uses soundfile for wav/flac; audioread otherwise."""
    suffix = audio_path.suffix.lower()
    if suffix in {".wav", ".flac"}:
        y, sr = sf.read(audio_path, always_2d=False)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        sr = int(sr)
    else:
        import audioread

        with audioread.audio_open(str(audio_path)) as source:
            sr = int(source.samplerate)
            channels = int(getattr(source, "channels", 1) or 1)
            chunks: list[np.ndarray] = []
            for frame in source:
                chunk = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
                chunk /= 32768.0
                chunks.append(chunk)
        if not chunks:
            raise ValueError(f"Empty audio: {audio_path}")
        y = np.concatenate(chunks)
        if channels > 1:
            usable = (len(y) // channels) * channels
            y = y[:usable].reshape(-1, channels).mean(axis=1)

    if target_sr is not None and target_sr != sr:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = int(target_sr)
    return y.astype(np.float32, copy=False), int(sr)


def _path_has_umich(*paths: Path) -> bool:
    return any(any(part.lower() == "umich" for part in Path(p).parts) for p in paths)


def _is_folder_labeled(rel: Path) -> bool:
    return len(rel.parts) >= 3 and rel.parts[1] in OSA_LABEL_TO_Y


def _resolve_condition_severity(
    rel: Path,
    stem: str,
    umich_meta: pd.DataFrame | None,
    raw_root: Path,
) -> tuple[str, str, dict] | None:
    """
    Resolve (condition, severity, extra_meta) for a TextGrid relative path.

    Supported layouts:
    - ``<condition>/<severity>/<file>.TextGrid`` (noisy / less_noisy)
    - ``UMICH/.../<file>.TextGrid`` (or ``raw_root`` under UMICH) with AHI labels
    """
    if _is_folder_labeled(rel):
        return rel.parts[0], rel.parts[1], {}

    use_umich = umich_meta is not None and (
        _path_has_umich(rel, raw_root) or stem in umich_meta.index
    )
    if not use_umich:
        return None
    if stem not in umich_meta.index:
        return None

    row = umich_meta.loc[stem]
    severity = row["severity"]
    if pd.isna(severity) or severity not in OSA_LABEL_TO_Y:
        return None
    extra = {
        "ahi": float(row["AHI"]) if pd.notna(row["AHI"]) else np.nan,
        "status": row["Status"] if "Status" in umich_meta.columns else None,
    }
    return "UMICH", str(severity), extra


def _write_manifests(df: pd.DataFrame, processed_root: Path) -> None:
    for (condition, severity), group in df.groupby(["condition", "severity"], sort=True):
        folder = processed_root / condition / severity
        folder.mkdir(parents=True, exist_ok=True)

        segment_cols = [
            "wav_name",
            "source_stem",
            "segment_index",
            "token",
            "xmin",
            "xmax",
            "duration_sec",
            "sample_rate",
            "source_audio",
            "source_textgrid",
            "wav_path",
        ]
        for optional in ("ahi", "status"):
            if optional in group.columns:
                segment_cols.append(optional)

        group[segment_cols].reset_index(drop=True).to_csv(
            folder / "segments.csv", index=False
        )
        group[["wav_name", "y", "y_name"]].reset_index(drop=True).to_csv(
            folder / "Y.csv", index=False
        )

    processed_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_root / "all_segments.csv", index=False)
    df[["wav_name", "wav_path", "condition", "severity", "y", "y_name"]].to_csv(
        processed_root / "all_Y.csv", index=False
    )


def _merge_global_manifests(
    processed_root: Path,
    new_df: pd.DataFrame,
    replace_conditions: set[str],
) -> pd.DataFrame:
    """Replace rows for selected conditions in existing global manifests."""
    existing_path = processed_root / "all_segments.csv"
    if existing_path.exists():
        old = pd.read_csv(existing_path)
        if "condition" in old.columns:
            old = old[~old["condition"].isin(replace_conditions)]
        else:
            old = pd.DataFrame()
        merged = pd.concat([old, new_df], ignore_index=True)
    else:
        merged = new_df
    _write_manifests(merged, processed_root)
    return merged


def build_segment_database(
    raw_root: str | Path = "data/raw",
    processed_root: str | Path = "data/processed",
    target_sr: int | None = None,
    overwrite: bool = True,
    umich_meta_xlsx: str | Path | None = DEFAULT_UMICH_META,
    merge_existing: bool = False,
) -> pd.DataFrame:
    """
    Crop patient intervals (labels starting with ``/``) into a segment database.

    Supports:
    - ``noisy`` / ``less_noisy`` severity folders
    - ``UMICH/MergedAudio`` recordings labeled via AHI metadata

    Skips any path under a ``Processed`` directory (vendor pre-cropped clips).
    """
    raw_root = Path(raw_root)
    processed_root = Path(processed_root)
    rows: list[dict] = []

    umich_meta = None
    textgrids = discover_textgrids(raw_root)
    needs_umich = _path_has_umich(raw_root) or any(
        _path_has_umich(tg.relative_to(raw_root))
        or not _is_folder_labeled(tg.relative_to(raw_root))
        for tg in textgrids
    )
    # Only load UMICH meta when something under this root looks unlabeled by folder.
    if needs_umich and umich_meta_xlsx is not None:
        unlabeled = [
            tg
            for tg in textgrids
            if not _is_folder_labeled(tg.relative_to(raw_root))
        ]
        if unlabeled or _path_has_umich(raw_root):
            meta_path = Path(umich_meta_xlsx)
            if meta_path.exists():
                umich_meta = load_umich_patient_meta(meta_path)

    for tg_path in tqdm(textgrids, desc="Processing TextGrids"):
        rel = tg_path.relative_to(raw_root)
        stem = tg_path.stem
        resolved = _resolve_condition_severity(rel, stem, umich_meta, raw_root)
        if resolved is None:
            if not _is_folder_labeled(rel):
                audio_path = find_audio_for_textgrid(tg_path)
                if audio_path is None:
                    print(f"Skipping (no audio): {rel}")
                elif not patient_intervals(tg_path):
                    print(f"Skipping (no patient intervals): {rel}")
                elif umich_meta is not None:
                    print(f"Skipping (no AHI/severity label): {rel}")
            continue

        condition, severity, extra = resolved
        audio_path = find_audio_for_textgrid(tg_path)
        if audio_path is None:
            print(f"Skipping (no audio): {rel}")
            continue

        intervals = patient_intervals(tg_path)
        if not intervals:
            print(f"Skipping (no patient intervals): {rel}")
            continue

        out_dir = processed_root / condition / severity / "wav"
        out_dir.mkdir(parents=True, exist_ok=True)

        y_audio, sr = load_mono_audio(audio_path, target_sr=target_sr)

        for idx, iv in enumerate(intervals):
            start = max(0, int(round(iv.xmin * sr)))
            end = min(len(y_audio), int(round(iv.xmax * sr)))
            if end <= start:
                continue

            token = sanitize_token(iv.text)
            wav_name = f"{stem}_{idx:03d}_{token}.wav"
            wav_path = out_dir / wav_name

            if overwrite or not wav_path.exists():
                sf.write(wav_path, y_audio[start:end], sr)

            row = {
                "condition": condition,
                "severity": severity,
                "y": OSA_LABEL_TO_Y[severity],
                "y_name": severity,
                "source_textgrid": str(tg_path.as_posix()),
                "source_audio": str(audio_path.as_posix()),
                "source_stem": stem,
                "segment_index": idx,
                "token": iv.text,
                "xmin": iv.xmin,
                "xmax": iv.xmax,
                "duration_sec": iv.duration,
                "sample_rate": sr,
                "wav_name": wav_name,
                "wav_path": str(wav_path.as_posix()),
            }
            if extra:
                row["ahi"] = extra.get("ahi")
                row["status"] = extra.get("status")
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    conditions = set(df["condition"].unique())

    if merge_existing:
        _merge_global_manifests(processed_root, df, replace_conditions=conditions)
    else:
        _write_manifests(df, processed_root)

    return df


def build_umich_segment_database(
    raw_root: str | Path = "data/raw/UMICH",
    processed_root: str | Path = "data/processed",
    meta_xlsx: str | Path = DEFAULT_UMICH_META,
    target_sr: int | None = None,
    overwrite: bool = True,
    merge_existing: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper: preprocess only UMICH and merge into global manifests."""
    return build_segment_database(
        raw_root=raw_root,
        processed_root=processed_root,
        target_sr=target_sr,
        overwrite=overwrite,
        umich_meta_xlsx=meta_xlsx,
        merge_existing=merge_existing,
    )
