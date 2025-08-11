# 🎤 ECE1508 Text-to-Speech Vocoder Pipeline

This repository contains a full pipeline to preprocess the [VCTK Corpus](https://datashare.ed.ac.uk/handle/10283/3443), generate mel-spectrograms, and synthesize waveform audio using a pretrained [HiFi-GAN](https://github.com/jik876/hifi-gan) vocoder.

---

## 📁 Project Structure

```
ECE1508/
├── data/
│   ├── processed/            # Processed data (mels + transcripts)
│   │   └── mels/             # Mel-spectrograms (.npy) + mel_mapping.csv
│   ├── raw/                  # Raw VCTK dataset
│   │   └── VCTK-Corpus-0.92/
│   └── .gitkeep
├── model_saved/              # Trained TTS model artifacts
│   ├── encoder.pt            # VQ-VAE encoder weights
│   ├── vq_layer.pt           # VQ codebook weights
│   ├── decoder.pt            # VQ-VAE decoder weights
│   ├── wavenet_prior.pt      # WaveNet prior weights
│   ├── config.json           # Model + metadata configuration
│   ├── vocab.json            # Token-to-id mapping
│   └── ...
├── notebooks/
│   └── demo.ipynb            # Demo notebook
├── outputs/                  
│   ├── eval_results_reconstruct.csv # Stage 1 evaluation
│   ├── eval_results_prior.csv       # Stage 2 evaluation
│   └── generated data               # Outputs from generate.py (.wav, .png)
├── pretrained_vocoder/
│   └── VCTK_V1/
│       ├── config.json       # HiFi-GAN generator config
│       └── generator_v1      # Pretrained HiFi-GAN generator weights
├── src/                      # All core scripts
│   ├── config.py             # Global constants & paths
│   ├── dataset.py            # Dataset & DataLoader utilities
│   ├── download_vctk.py      # Download & extract VCTK corpus
│   ├── evaluate.py           # Stage 1 & Stage 2 evaluation (MCD, cosine)
│   ├── generate.py           # Inference from trained model
│   ├── hifigan/              # HiFi-GAN modules
│   │   ├── env.py
│   │   ├── meldataset.py
│   │   ├── models.py
│   │   └── ...
│   ├── model.py              # TTSSystem, VQ-VAE, WaveNet prior
│   ├── preprocess_vctk.py    # Extract mels from mic1 + transcript mapping
│   ├── test_vocoder.py       # Test vocoder on stored mels
│   ├── tokenizer.py          # Simple tokenizer
│   ├── train.py              # Train Stage 1 (VQ-VAE) & Stage 2 (WaveNet)
│   └── vocode.py             # HiFi-GAN vocoder load & audio utils
├── venv/                     # Virtual environment (gitignored)
├── .gitignore
├── dataset_config.json
├── requirements.txt
└── README.md
```

---

# 🎤 ECE1508 TTS — Quickstart

**Goal:** Download VCTK, install dependencies (using *your* PyTorch/Python), then run the demo notebook.

---

## 1) Get the data (VCTK 0.92)
**Option A (recommended):**
```bash
python src/download_vctk.py
```
This downloads & extracts to `data/raw/VCTK-Corpus-0.92/`.

**Option B (manual):**
Download VCTK 0.92 from the Edinburgh DataShare page and extract to:
```
data/raw/VCTK-Corpus-0.92/
├── wav48_silence_trimmed/
└── txt/
```

---

## 2) Install dependencies
Create/activate a virtual environment (examples):

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

### Install *your* PyTorch first
Install the PyTorch build that matches **your** Python, OS, and CUDA.
> Tip: use the official selector on pytorch.org to get the exact command for your system.

### Then install the repo requirements
```bash
pip install -r requirements.txt
```
> Note: If `requirements.txt` includes any torch packages and pip tries to change your PyTorch install, cancel, install PyTorch first, then re-run the requirements install.

---

## 3) Run the demo
Open the notebook and run all cells:

```bash
jupyter lab notebooks/demo.ipynb
# or
jupyter notebook notebooks/demo.ipynb
```

The demo reads mels (if present), uses the pretrained HiFi-GAN vocoder, and writes audio, graphs, loss curves, and evaluation results to `outputs/`.

---

## 📦 Output naming convention (Stage 1 vs Stage 2)

All artifacts are written to `outputs/`. Filenames are structured so you can tell **which pipeline stage** produced them and whether they are **original, reconstructed, or generated**.

### Keys
- **`{spk}`** – VCTK speaker ID, e.g., `p225`  
- **`{utt}`** – utterance ID (3 digits), e.g., `001`  
- **`mic1`** – microphone channel used from VCTK (this repo standardizes on `mic1`)  
- **Suffix** – indicates content type: `original`, `recon`, or `generated`

### Ground-truth (source) files
These are copied/derived from the VCTK dataset and used as references.
- `{spk}_{spk}_{utt}_mic1_original.wav` – ground-truth waveform from VCTK.  
- `{spk}_{spk}_{utt}_mic1_original_mel.npy` – mel-spectrogram array (float32, shape `[n_mels, T]`).  
- `{spk}_{spk}_{utt}_mic1_original_mel.png` – visualization of the mel above.

### Stage 1 — **Reconstruction** (VQ‑VAE encode → quantize → decode)
These come from passing the **original mel** through Stage 1 and then vocoding.
- `{spk}_{spk}_{utt}_mic1_recon.wav` – vocoded waveform reconstructed by Stage 1.  
- `{spk}_{spk}_{utt}_mic1_recon_mel.npy` – reconstructed mel array from Stage 1.  
- `{spk}_{spk}_{utt}_mic1_recon_mel.png` – visualization of the reconstructed mel.

> **Interpretation:** “recon” = Stage 1 output. Metrics comparing `original` vs `recon` are reported in `outputs/eval_results_reconstruct.csv`.

### Stage 2 — **Generated** (Prior / Code Predictor from text + speaker)
These come from predicting a mel **from text + speaker** (without using the ground-truth mel) and then vocoding.
- `{spk}_generated.wav` – Stage 2 generated waveform.  
- `{spk}_generated_mel.npy` – generated mel array from Stage 2.  
- `{spk}_generated_mel.png` – visualization of the generated mel.

> **Interpretation:** “generated” = Stage 2 output. Metrics comparing `original` vs `generated` are reported in `outputs/eval_results_prior.csv`.

### Quick examples
- `p226_p226_001_mic1_recon.wav` → **Stage 1 reconstruction** for speaker **p226**, utterance **001** (mic1).  
- `p226_generated.wav` → **Stage 2 generated** sample for speaker **p226**.  
- `p225_p225_001_mic1_original_mel.png` → ground-truth mel image for speaker **p225**, utterance **001**.

### Notes
- For each mel we usually save **both** the raw array (`.npy`) and a plotted image (`.png`).  
- Filenames may be extended with extra tags when you run batched prompts or multiple texts (e.g., `p226_generated_02.wav`). If you add custom tags, prefer appending `_NN` just before the extension to keep globbing easy.
