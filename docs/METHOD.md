# Method notes

## Goal

Classify OSA severity from acoustic features of speech recordings.

## Labels

Severity folders used in this repo:

| Folder | Meaning |
|---|---|
| `No sleep apnea` | Control / no clinically relevant OSA |
| `Mild & Moderate` | Mid-range OSA severity |
| `Severe` | High OSA severity |

## Recording conditions

| Folder | Meaning |
|---|---|
| `data/raw/noisy` | Noisier acquisition conditions |
| `data/raw/less_noisy` | Cleaner acquisition conditions |

These are recording-quality splits, independent of OSA label.

## Current analysis flow

1. **Preprocess** (`notebooks/00_preprocess_textgrid_segments.ipynb`):
   - Pair each audio file with its TextGrid
   - Keep only patient intervals whose labels start with `/` (e.g. `/saah/-f`)
   - Prefer the `union` tier; if empty, fall back to any tier with `/...` labels
   - Crop those intervals to wav segments
   - Write per-folder `segments.csv` (`xmin`/`xmax`) and `Y.csv` (OSA label)
2. Load segment metadata / processed wavs.
3. Optionally estimate SNR and apply adaptive spectral subtraction denoising.
4. Extract acoustic features (entropy, MFCC, chroma, spectral stats, band power, etc.).
5. Save combined demographic + acoustic feature tables for downstream modeling.

## Processed data layout

```text
data/processed/<condition>/<severity>/
  wav/           # cropped patient recordings
  segments.csv   # xmin, xmax, token, source paths
  Y.csv          # wav_name, y, y_name
```

Label encoding in `Y.csv`:

| y | y_name |
|---|---|
| 0 | No sleep apnea |
| 1 | Mild & Moderate |
| 2 | Severe |

## Next planned steps

- Point feature notebooks at local `data/processed/` instead of external `R:\` drives
- Add classification and evaluation notebooks under `notebooks/`
- Store figures under `results/`
