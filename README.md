# KITE-Apnea

Research project for detecting and classifying **Obstructive Sleep Apnea (OSA)** severity from speech acoustics.

## Research question

Can acoustic features extracted from speech (vowels / speech segments) help distinguish OSA severity levels:

- No sleep apnea
- Mild & Moderate
- Severe

## Pipeline overview

```text
Audio (+ TextGrid annotations)
        │
        ▼
Optional denoising + SNR estimation
        │
        ▼
Acoustic feature extraction (MFCC, spectral, entropy, …)
        │
        ▼
Feature tables → classification / analysis (next stage)
```

## Project structure

```text
KITE-Apnea/
├── README.md
├── requirements.txt
├── .venv/                      # local Python environment (not committed)
├── data/
│   ├── raw/
│   │   ├── noisy/              # noisier recordings by OSA severity
│   │   └── less_noisy/         # cleaner recordings by OSA severity
│   └── processed/              # extracted feature tables (outputs go here)
├── notebooks/
│   ├── 01_acoustic_feature_extraction.ipynb
│   └── 02_acoustic_feature_extraction_denoising.ipynb
├── src/                        # shared Python helpers (to be filled later)
├── docs/                       # method notes and project docs
└── results/                    # figures, metrics, reports
```

### Data notes

Each sample is typically a pair of:

- audio (`.wav` or `.mp3`)
- annotation (`.TextGrid` from Praat) marking speech / non-speech and vowel segments

`noisy` vs `less_noisy` reflects recording condition quality, not OSA label.

### Notebooks

| Notebook | Purpose |
|---|---|
| `00_preprocess_textgrid_segments.ipynb` | Crop `/...` TextGrid patient intervals → wav database + CSV/Y labels |
| `01_acoustic_feature_extraction.ipynb` | Extract acoustic features from metadata-linked audio segments |
| `02_acoustic_feature_extraction_denoising.ipynb` | Same pipeline with adaptive denoising + SNR |
| `03_feature_extraction_processed.ipynb` | Extract features from `data/processed/` → `results/tables/` |
| `04_classification_patient_stratified.ipynb` | Classify OSA with patient-level stratified train/test split |

> Note: notebooks currently point to external Excel metadata paths (`R:\...`). Update those paths for your machine before running.

## Setup

This project uses **Python 3.12** (required for `torchaudio` compatibility).

```bash
cd KITE-Apnea
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional: select the Jupyter kernel **Python (KITE-Apnea)** if registered.

## Status

- [x] Sample annotated speech data organized by noise condition and OSA severity
- [x] TextGrid preprocessing → patient segment database (`data/processed/`)
- [x] Acoustic feature extraction notebooks
- [x] Denoising + SNR variant
- [ ] Point feature notebooks at local processed data
- [ ] Shared `src/` feature/denoising modules
- [ ] Classification / evaluation stage
- [ ] Results and figures

## Quick glossary

- **OSA**: Obstructive Sleep Apnea
- **AHI**: Apnea–Hypopnea Index (events per hour; clinical severity measure)
- **TextGrid**: Praat annotation file with time-aligned labels for audio
