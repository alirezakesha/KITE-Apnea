"""Acoustic feature extraction for OSA speech segments."""

from __future__ import annotations

import warnings
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import scipy
import soundfile as sf
from scipy import signal
from tqdm import tqdm

# Short human-readable meaning for each extracted feature.
FEATURE_GLOSSARY: dict[str, str] = {
    "mean": "Average amplitude of the waveform (overall signal level).",
    "var": "Variance of amplitude — how much the signal fluctuates around its mean.",
    "skew": "Asymmetry of the amplitude distribution (positive = more positive peaks).",
    "kurt": "Kurtosis — peakedness/tailedness of amplitude distribution (spikiness).",
    "range": "Peak-to-peak amplitude span (max − min).",
    "diff_SMA": "Sum of absolute sample-to-sample changes — total waveform roughness/activity.",
    "shEnt": "Shannon entropy of the amplitude histogram — unpredictability of the waveform.",
    "logEnt": "Log-energy entropy of the amplitude histogram — another disorder measure.",
    "spec_centroid": "Spectral centroid — brightness; center of mass of the spectrum (Hz-like).",
    "spec_bandwith": "Spectral bandwidth — how wide the spectrum is around the centroid.",
    "spec_flatness": "Spectral flatness — noise-like (high) vs tonal (low) spectrum.",
    "spec_rolloff": "Spectral rolloff — frequency below which most spectral energy lies.",
    "zero_crossing": "Zero-crossing rate — how often the signal changes sign (noisiness/fricatives).",
    "tempgram_mean": "Mean tempogram energy — average rhythmic/periodic structure strength.",
    "tempgram_var": "Variance of tempogram — variability of rhythmic structure over time.",
    "tempgram_kurt": "Kurtosis of tempogram — peakedness of tempo-related energy.",
    "tempgram_skew": "Skewness of tempogram — asymmetry of tempo-related energy.",
    "bandPow0_10": "Relative power in the lowest frequency band (band 1 of 6).",
    "bandPow10_20": "Relative power in frequency band 2 of 6.",
    "bandPow20_30": "Relative power in frequency band 3 of 6.",
    "bandPow30_40": "Relative power in frequency band 4 of 6.",
    "bandPow40_50": "Relative power in frequency band 5 of 6.",
    "bandPow50_60": "Relative power in the highest frequency band (band 6 of 6).",
    "PXX_skew": "Skewness of the Welch power spectral density (PSD).",
    "PXX_RMS": "RMS of the PSD — overall spectral energy magnitude.",
    "PXX_mean": "Mean of the PSD — average spectral power.",
    "PXX_range": "Range of the PSD (max − min spectral power).",
    "PXX_shEnt": "Shannon entropy of the PSD — spectral unpredictability/complexity.",
    "PXX_logEnt": "Log-energy entropy of the PSD.",
    "PXX_diff_SMA": "Sum of absolute adjacent PSD differences — spectral roughness.",
}

for _i in range(13):
    FEATURE_GLOSSARY[f"mfcc_{_i}"] = (
        f"MFCC coefficient {_i} — compact timbre/shape cue from the mel spectrum "
        f"(0 ≈ overall energy; higher ≈ finer spectral detail)."
    )
    FEATURE_GLOSSARY[f"dmfcc_{_i}"] = (
        f"Delta-MFCC {_i} — first difference of MFCC {_i} over time (dynamics)."
    )
    FEATURE_GLOSSARY[f"ddmfcc_{_i}"] = (
        f"Delta-delta MFCC {_i} — second difference of MFCC {_i} (acceleration)."
    )

for _i in range(12):
    FEATURE_GLOSSARY[f"chroma{_i}"] = (
        f"Chroma bin {_i}/12 — energy in one pitch-class (harmonic/tonal content)."
    )

for _i in range(7):
    FEATURE_GLOSSARY[f"spec_contrast{_i}"] = (
        f"Spectral contrast band {_i} — peak-vs-valley contrast in a frequency region."
    )

for _i in range(4):
    FEATURE_GLOSSARY[f"poly{_i}"] = (
        f"Polynomial spectrogram coefficient {_i} (order-3 fit) — smooth spectral shape cue."
    )


def features_with_meanings(features: dict[str, float]) -> pd.DataFrame:
    """Return a table of feature values with glossary meanings."""
    rows = [
        {
            "feature": name,
            "value": value,
            "meaning": FEATURE_GLOSSARY.get(name, "Custom / undocumented feature."),
        }
        for name, value in features.items()
    ]
    return pd.DataFrame(rows)


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def log_ent(sig_hist: np.ndarray) -> float:
    return float(np.sum(np.log(sig_hist + 1e-6) ** 2))


def shannon_ent(y: np.ndarray) -> tuple[np.ndarray, float]:
    y = np.asarray(y, dtype=np.float64)
    if len(y) < 2 or np.allclose(y.std(), 0):
        return np.array([1.0]), 0.0

    binwidth = (3.49 * y.std()) / (np.power(len(y), 1 / 3))
    if not np.isfinite(binwidth) or binwidth <= 0:
        return np.array([1.0]), 0.0

    bins = np.arange(y.min(), y.max() + binwidth, binwidth)
    if len(bins) < 2:
        return np.array([1.0]), 0.0

    counts, _ = np.histogram(y, bins=bins)
    pdf = counts / max(counts.sum(), 1)
    return pdf, float(scipy.stats.entropy(pdf))


def bandpower(x: np.ndarray, fs: int, fmin: float, fmax: float) -> float:
    f, pxx = scipy.signal.periodogram(x, fs=fs)
    mean_p = pxx.mean()
    if mean_p <= 0:
        return 0.0
    pxx = pxx / mean_p
    if fmin >= f.max() or fmax <= f.min():
        return 0.0
    ind_min = max(int(np.argmax(f > fmin) - 1), 0)
    ind_max = max(int(np.argmax(f > fmax) - 1), ind_min + 1)
    return _trapz(pxx[ind_min:ind_max], f[ind_min:ind_max])


def extract_features(input_signal: np.ndarray, sr: int) -> dict[str, float]:
    """Extract the project's acoustic feature set from one mono waveform."""
    s = np.asarray(input_signal, dtype=np.float64)
    if len(s) < 16:
        raise ValueError("Signal too short for feature extraction")

    # Speed/stability: work at 16 kHz for feature computation
    target_sr = 16000
    if sr != target_sr:
        s = librosa.resample(s.astype(np.float32), orig_sr=sr, target_sr=target_sr).astype(
            np.float64
        )
        sr = target_sr

    d: dict[str, float] = {}
    pdf, ent = shannon_ent(s)

    d["mean"] = float(np.mean(s))
    d["var"] = float(np.var(s))
    d["skew"] = float(scipy.stats.skew(s))
    d["kurt"] = float(scipy.stats.kurtosis(s))
    d["range"] = float(s.max() - s.min())
    d["diff_SMA"] = float(np.abs(np.diff(s, 1)).sum())
    d["shEnt"] = ent
    d["logEnt"] = log_ent(pdf)

    std = s.std()
    if std <= 0 or not np.isfinite(std):
        s_norm = s - s.mean()
    else:
        s_norm = (s - s.mean()) / std

    hop_length = 512

    # MFCC / delta / delta-delta
    mfccs = librosa.feature.mfcc(y=s_norm, sr=sr, n_mfcc=13, hop_length=hop_length)
    m = np.median(mfccs, axis=1)
    mfcc_delta = np.diff(mfccs, 1)
    mdelta = np.median(mfcc_delta, axis=1) if mfcc_delta.size else np.zeros(13)
    mfcc_deltadelta = np.diff(mfcc_delta, 1)
    mdeltadelta = (
        np.median(mfcc_deltadelta, axis=1) if mfcc_deltadelta.size else np.zeros(13)
    )

    for z in range(13):
        d[f"mfcc_{z}"] = float(m[z])
        d[f"dmfcc_{z}"] = float(mdelta[z]) if z < len(mdelta) else 0.0
        d[f"ddmfcc_{z}"] = float(mdeltadelta[z]) if z < len(mdeltadelta) else 0.0

    # Chroma
    S = np.abs(librosa.stft(s_norm, hop_length=hop_length)) ** 2
    chroma = librosa.feature.chroma_stft(S=S, sr=sr, hop_length=hop_length)
    ch_med = np.median(chroma, axis=1)
    for z in range(12):
        d[f"chroma{z}"] = float(ch_med[z])

    # Spectral
    contr = librosa.feature.spectral_contrast(
        y=s_norm, sr=sr, n_bands=6, hop_length=hop_length
    )
    contr_med = np.median(contr, axis=1)
    for z in range(7):
        d[f"spec_contrast{z}"] = float(contr_med[z])

    d["spec_centroid"] = float(
        np.median(librosa.feature.spectral_centroid(y=s_norm, sr=sr, hop_length=hop_length))
    )
    d["spec_bandwith"] = float(
        np.median(librosa.feature.spectral_bandwidth(y=s_norm, sr=sr, hop_length=hop_length))
    )
    d["spec_flatness"] = float(
        np.median(librosa.feature.spectral_flatness(y=s_norm, hop_length=hop_length))
    )
    d["spec_rolloff"] = float(
        np.median(librosa.feature.spectral_rolloff(y=s_norm, sr=sr, hop_length=hop_length))
    )

    poly_feat = librosa.feature.poly_features(
        y=s_norm, sr=sr, order=3, hop_length=hop_length
    )
    poly_med = np.median(poly_feat, axis=1)
    for z in range(4):
        d[f"poly{z}"] = float(poly_med[z])

    frame_length = min(2048, len(s_norm))
    d["zero_crossing"] = float(
        np.median(
            librosa.feature.zero_crossing_rate(
                y=s_norm, frame_length=frame_length, hop_length=hop_length
            ),
            axis=1,
        )[0]
    )

    temp_gram = librosa.feature.tempogram(
        y=s_norm, sr=sr, hop_length=hop_length, win_length=min(384, max(len(s_norm) // 4, 32))
    )
    d["tempgram_mean"] = float(np.mean(temp_gram))
    d["tempgram_var"] = float(np.var(temp_gram))
    d["tempgram_kurt"] = float(scipy.stats.kurtosis(temp_gram).mean())
    d["tempgram_skew"] = float(scipy.stats.skew(temp_gram).mean())

    # Band powers
    d["bandPow0_10"] = bandpower(s_norm, sr, 0.1, int(sr / 12))
    d["bandPow10_20"] = bandpower(s_norm, sr, int(sr / 12), int(2 * sr / 12))
    d["bandPow20_30"] = bandpower(s_norm, sr, int(2 * sr / 12), int(3 * sr / 12))
    d["bandPow30_40"] = bandpower(s_norm, sr, int(3 * sr / 12), int(4 * sr / 12))
    d["bandPow40_50"] = bandpower(s_norm, sr, int(4 * sr / 12), int(5 * sr / 12))
    d["bandPow50_60"] = bandpower(s_norm, sr, int(5 * sr / 12), int(sr / 2))

    # Welch PSD summary
    nperseg = min(16, len(s_norm))
    noverlap = min(15, max(nperseg - 1, 0))
    f, pxx = signal.welch(
        s_norm,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=2048,
    )
    cutoff = np.where(f > 7200)[0]
    if len(cutoff):
        pxx = pxx[: max(cutoff[0] - 1, 1)]
    if len(pxx) == 0:
        pxx = np.array([0.0])

    d["PXX_skew"] = float(scipy.stats.skew(pxx))
    d["PXX_RMS"] = float(np.sqrt(np.mean(pxx**2)))
    d["PXX_mean"] = float(pxx.mean())
    d["PXX_range"] = float(pxx.max() - pxx.min())
    pdf_p, ent_p = shannon_ent(pxx)
    d["PXX_shEnt"] = ent_p
    d["PXX_logEnt"] = log_ent(pdf_p)
    d["PXX_diff_SMA"] = float(np.abs(np.diff(pxx, 1)).sum()) if len(pxx) > 1 else 0.0

    return d


def extract_features_from_manifest(
    segments_csv: str | Path = "data/processed/all_segments.csv",
    output_dir: str | Path = "results/tables",
    save_prefix: str = "acoustic_features",
    exclude_sentences: bool = True,
) -> pd.DataFrame:
    """
    Extract features for every processed segment and save tables under ``output_dir``.

    Writes:
    - ``{save_prefix}_all.csv``
    - ``{save_prefix}_{condition}_{severity_slug}.csv`` per folder
    - ``{save_prefix}_X.csv`` / ``{save_prefix}_Y.csv`` for modeling
    """
    segments_csv = Path(segments_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(segments_csv)
    if exclude_sentences:
        meta = meta[~meta["token"].astype(str).str.contains("sentence", case=False, na=False)]
        meta = meta.reset_index(drop=True)

    rows: list[dict] = []
    failures: list[dict] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Extracting features"):
            wav_path = Path(row["wav_path"])
            try:
                y, sr = sf.read(wav_path, always_2d=False)
                y = np.asarray(y, dtype=np.float32)
                if y.ndim > 1:
                    y = y.mean(axis=1)
                feats = extract_features(y, int(sr))
                record = {
                    "wav_name": row["wav_name"],
                    "wav_path": row["wav_path"],
                    "condition": row["condition"],
                    "severity": row["severity"],
                    "y": int(row["y"]),
                    "y_name": row["y_name"],
                    "token": row["token"],
                    "source_stem": row["source_stem"],
                    "xmin": row["xmin"],
                    "xmax": row["xmax"],
                    "duration_sec": row["duration_sec"],
                    "sample_rate_source": int(sr),
                    "sample_rate_features": 16000,
                }
                record.update(feats)
                rows.append(record)
            except Exception as exc:  # keep going; log failure
                failures.append(
                    {
                        "wav_name": row.get("wav_name"),
                        "wav_path": str(wav_path),
                        "error": str(exc),
                    }
                )

    if not rows:
        raise RuntimeError("No features extracted. Check processed wav files.")

    df = pd.DataFrame(rows)

    # Full table
    all_path = output_dir / f"{save_prefix}_all.csv"
    df.to_csv(all_path, index=False)

    # Per condition/severity
    for (condition, severity), group in df.groupby(["condition", "severity"], sort=True):
        slug = (
            f"{condition}__{severity}".replace(" ", "_")
            .replace("&", "and")
            .replace("/", "-")
        )
        group.to_csv(output_dir / f"{save_prefix}_{slug}.csv", index=False)

    # Modeling matrices
    meta_cols = {
        "wav_name",
        "wav_path",
        "condition",
        "severity",
        "y",
        "y_name",
        "token",
        "source_stem",
        "xmin",
        "xmax",
        "duration_sec",
        "sample_rate_source",
        "sample_rate_features",
    }
    feature_cols = [c for c in df.columns if c not in meta_cols]
    x_df = df[["wav_name", *feature_cols]]
    y_df = df[["wav_name", "y", "y_name", "condition", "severity", "token"]]
    x_df.to_csv(output_dir / f"{save_prefix}_X.csv", index=False)
    y_df.to_csv(output_dir / f"{save_prefix}_Y.csv", index=False)

    if failures:
        pd.DataFrame(failures).to_csv(output_dir / f"{save_prefix}_failures.csv", index=False)

    print(f"Saved {len(df)} rows to {all_path}")
    print(f"Features: {len(feature_cols)} | Failures: {len(failures)}")
    return df
