#!/usr/bin/env python3
"""Add background noise to speech wavs (audiomentations.AddBackgroundNoise).

Examples
--------
# Random noise per file, default SNR=20, output next to source as <source>_augmented
python scripts/add_background_noise.py \\
    data/processed/less_noisy/Severe/wav \\
    data/augmentation_noise/ms_snsd

# Fixed SNR + specific noise + custom output
python scripts/add_background_noise.py \\
    data/processed/less_noisy/Severe/wav \\
    data/augmentation_noise/ms_snsd \\
    data/augmented/severe_park \\
    --snr 10 \\
    --noise Park_1.wav
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from pathlib import Path

# Writable Numba cache (librosa / audiomentations)
_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NUMBA_CACHE_DIR", str(_ROOT / ".numba_cache"))

import audiomentations as A
import numpy as np
import soundfile as sf
from tqdm import tqdm

AUDIO_EXTS = {".wav", ".flac", ".ogg"}
DEFAULT_SNR_DB = 20.0


def discover_audio(folder: Path, recursive: bool = True) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Source folder not found: {folder}")
    pattern = "**/*" if recursive else "*"
    files = [
        p
        for p in sorted(folder.glob(pattern))
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]
    if not files:
        raise FileNotFoundError(f"No audio files found in: {folder}")
    return files


def discover_noises(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Noise folder not found: {folder}")
    noises = [
        p
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]
    if not noises:
        raise FileNotFoundError(f"No noise audio files found in: {folder}")
    return noises


def resolve_noise(noise_folder: Path, noise_name: str | None, rng: random.Random) -> Path:
    noises = discover_noises(noise_folder)
    if noise_name is None:
        return rng.choice(noises)

    # Accept bare stem, filename, or relative path under the noise folder
    candidates = [
        noise_folder / noise_name,
        noise_folder / f"{noise_name}.wav",
        Path(noise_name),
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()

    by_name = {p.name.lower(): p for p in noises}
    by_stem = {p.stem.lower(): p for p in noises}
    key = Path(noise_name).name.lower()
    stem = Path(noise_name).stem.lower()
    if key in by_name:
        return by_name[key]
    if stem in by_stem:
        return by_stem[stem]

    available = ", ".join(p.name for p in noises[:12])
    more = "" if len(noises) <= 12 else f", ... ({len(noises)} total)"
    raise FileNotFoundError(
        f"Noise '{noise_name}' not found under {noise_folder}. Available: {available}{more}"
    )


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(path, always_2d=False)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, int(sr)


def add_background_noise(
    speech: np.ndarray,
    sr: int,
    noise_path: Path,
    snr_db: float,
) -> np.ndarray:
    aug = A.AddBackgroundNoise(
        sounds_path=str(noise_path),
        min_snr_db=float(snr_db),
        max_snr_db=float(snr_db),
        p=1.0,
    )
    return np.asarray(aug(samples=speech.copy(), sample_rate=sr), dtype=np.float32)


def default_output_dir(source_folder: Path) -> Path:
    return source_folder.parent / f"{source_folder.name}_augmented"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Add background noise to speech wavs using audiomentations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("source_folder", type=Path, help="Folder of clean speech audio")
    p.add_argument(
        "augmentation_noise_folder",
        type=Path,
        help="Folder of noise wavs (picked randomly unless --noise is set)",
    )
    p.add_argument(
        "output_folder",
        type=Path,
        nargs="?",
        default=None,
        help="Where to write augmented wavs (default: <source>_augmented next to source)",
    )
    p.add_argument(
        "--snr",
        type=float,
        default=DEFAULT_SNR_DB,
        help="SNR in dB (lower = louder noise)",
    )
    p.add_argument(
        "--noise",
        type=str,
        default=None,
        help="Specific noise file name/stem (e.g. Park_1 or Park_1.wav). "
        "If omitted, a random noise is chosen per speech file.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for random noise selection",
    )
    p.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only read audio directly in source_folder (no subfolders)",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_folder = args.source_folder.resolve()
    noise_folder = args.augmentation_noise_folder.resolve()
    output_folder = (
        args.output_folder.resolve()
        if args.output_folder is not None
        else default_output_dir(source_folder)
    )

    speech_files = discover_audio(source_folder, recursive=not args.no_recursive)
    noises = discover_noises(noise_folder)
    rng = random.Random(args.seed)

    # Validate --noise early if provided
    fixed_noise = (
        resolve_noise(noise_folder, args.noise, rng) if args.noise is not None else None
    )

    output_folder.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict] = []

    print(f"Source:  {source_folder}  ({len(speech_files)} files)")
    print(f"Noise:   {noise_folder}  ({len(noises)} files)")
    print(f"Output:  {output_folder}")
    print(f"SNR:     {args.snr} dB")
    print(f"Noise pick: {'fixed -> ' + fixed_noise.name if fixed_noise else 'random per file'}")

    for speech_path in tqdm(speech_files, desc="Augmenting"):
        noise_path = fixed_noise or resolve_noise(noise_folder, None, rng)
        out_name = f"{speech_path.stem}_{noise_path.stem}{speech_path.suffix.lower()}"

        # Preserve relative subfolders when source is recursive
        try:
            rel_parent = speech_path.parent.relative_to(source_folder)
        except ValueError:
            rel_parent = Path(".")
        out_path = output_folder / rel_parent / out_name
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and not args.overwrite:
            manifest_rows.append(
                {
                    "source": str(speech_path),
                    "noise": str(noise_path),
                    "output": str(out_path),
                    "snr_db": args.snr,
                    "skipped": True,
                }
            )
            continue

        speech, sr = load_mono(speech_path)
        mixed = add_background_noise(speech, sr, noise_path, snr_db=args.snr)
        sf.write(out_path, mixed, sr)

        manifest_rows.append(
            {
                "source": str(speech_path),
                "noise": str(noise_path),
                "output": str(out_path),
                "snr_db": args.snr,
                "skipped": False,
            }
        )

    manifest_path = output_folder / "augmentation_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["source", "noise", "output", "snr_db", "skipped"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    n_written = sum(1 for r in manifest_rows if not r["skipped"])
    n_skipped = sum(1 for r in manifest_rows if r["skipped"])
    print(f"Wrote {n_written} files ({n_skipped} skipped). Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
