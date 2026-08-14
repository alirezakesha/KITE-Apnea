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



## Setup

This project uses **Python 3.12** (required for `torchaudio` compatibility).

```bash
cd KITE-Apnea
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Add background noise to processed speech wavs with `audiomentations.AddBackgroundNoise`.

```bash
# Random noise per file, SNR=20 (default), output = <source>_augmented
python scripts/add_background_noise.py \
  data/processed/less_noisy/Severe/wav \
  data/augmentation_noise/ms_snsd

# Custom output + SNR + specific noise
python scripts/add_background_noise.py \
  data/processed/less_noisy/Severe/wav \
  data/augmentation_noise/ms_snsd \
  path/to/output \
  --snr 10 \
  --noise Park_1.wav
```

Outputs are named `{original_stem}_{noise_stem}.wav`. A manifest CSV is written in the output folder.
