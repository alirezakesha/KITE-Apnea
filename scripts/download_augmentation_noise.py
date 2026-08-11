#!/usr/bin/env python3
"""Download real ambient-noise banks for audiomentations.AddBackgroundNoise.

Sources (all free/open for research use — check each license before redistribution):
  - MS-SNSD noise_train (Microsoft): HVAC, cafe, traffic, etc.
  - DEMAND 16 kHz (selected indoor/outdoor scenes): real room/street ambience

Usage:
  python scripts/download_augmentation_noise.py
  python scripts/download_augmentation_noise.py --skip-demand
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "augmentation_noise"
MS_SNSD_DIR = OUT / "ms_snsd"
DEMAND_DIR = OUT / "demand"
SYNTH_DIR = OUT / "synthetic"

GITHUB_API = "https://api.github.com/repos/microsoft/MS-SNSD/contents/noise_train"
ZENODO_FILES = "https://zenodo.org/api/records/1227121/files/{name}/content"

# Indoor / mild outdoor scenes useful for clinic-like speech recordings.
DEMAND_SCENES = (
    "OOFFICE_16k.zip",
    "DLIVING_16k.zip",
    "OHALLWAY_16k.zip",
    "OMEETING_16k.zip",
    "DWASHING_16k.zip",
    "PCAFETER_16k.zip",
)


def _download(url: str, dest: Path | None = None) -> bytes:
    req = Request(url, headers={"User-Agent": "KITE-Apnea-noise-downloader"})
    with urlopen(req, timeout=120) as resp:
        data = resp.read()
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return data


def move_synthetic_aside() -> None:
    """Keep the old generated noises, but out of the default real bank."""
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("white_roomtone.wav", "pink_ambient.wav", "brown_hum.wav"):
        src = OUT / name
        if src.exists():
            dest = SYNTH_DIR / name
            if not dest.exists():
                shutil.move(str(src), str(dest))
                print(f"moved {name} -> synthetic/")


def download_ms_snsd(force: bool = False) -> int:
    MS_SNSD_DIR.mkdir(parents=True, exist_ok=True)
    listing = json.loads(_download(GITHUB_API).decode("utf-8"))
    if not isinstance(listing, list):
        raise RuntimeError(f"Unexpected GitHub API response: {listing}")

    n = 0
    for item in listing:
        if item.get("type") != "file" or not item["name"].lower().endswith(".wav"):
            continue
        dest = MS_SNSD_DIR / item["name"]
        if dest.exists() and not force:
            n += 1
            continue
        url = item.get("download_url")
        if not url:
            continue
        print(f"MS-SNSD  {item['name']}")
        _download(url, dest)
        n += 1
    return n


def download_demand(force: bool = False) -> int:
    DEMAND_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for zip_name in DEMAND_SCENES:
        scene = zip_name.replace("_16k.zip", "")
        # Prefer a single channel to keep disk use reasonable.
        dest = DEMAND_DIR / f"{scene}_ch01.wav"
        if dest.exists() and not force:
            n += 1
            continue
        url = ZENODO_FILES.format(name=zip_name)
        print(f"DEMAND   {zip_name}")
        blob = _download(url)
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            # Typical layout: SCENE/ch01.wav ... ch16.wav
            candidates = [
                name
                for name in zf.namelist()
                if name.lower().endswith("ch01.wav") or name.lower().endswith("/ch1.wav")
            ]
            if not candidates:
                candidates = [name for name in zf.namelist() if name.lower().endswith(".wav")]
            if not candidates:
                print(f"  warning: no wav in {zip_name}")
                continue
            chosen = sorted(candidates)[0]
            dest.write_bytes(zf.read(chosen))
            print(f"  extracted {chosen} -> {dest.name}")
            n += 1
    return n


def write_readme(ms_count: int, demand_count: int) -> None:
    readme = OUT / "README.md"
    readme.write_text(
        f"""# Augmentation noise bank

Real ambient noises for `audiomentations.AddBackgroundNoise`.

## Layout

| Folder | Source | Files |
|---|---|---|
| `ms_snsd/` | [MS-SNSD](https://github.com/microsoft/MS-SNSD) `noise_train` | {ms_count} |
| `demand/` | [DEMAND](https://zenodo.org/records/1227121) 16 kHz (ch01) | {demand_count} |
| `synthetic/` | Generated placeholders (white/pink/brown) | optional |

Point `sounds_path` at `{OUT.as_posix()}` (recursive) or a subfolder.

## Re-download

```bash
python scripts/download_augmentation_noise.py
```

## Licenses

- MS-SNSD: see upstream repo (noise from Freesound CC0 + DEMAND CC BY-SA)
- DEMAND: CC BY-SA 3.0
""",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-demand", action="store_true")
    parser.add_argument("--skip-ms-snsd", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    move_synthetic_aside()

    ms_count = 0
    demand_count = 0
    if not args.skip_ms_snsd:
        ms_count = download_ms_snsd(force=args.force)
    if not args.skip_demand:
        demand_count = download_demand(force=args.force)

    write_readme(ms_count, demand_count)
    print(f"\nDone. MS-SNSD={ms_count}  DEMAND={demand_count}")
    print(f"Noise root: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
