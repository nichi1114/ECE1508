import torch
import os
from pathlib import Path

# === Project root (parent directory of src/) ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# === Paths ===
MEL_DIR = str(PROJECT_ROOT / "data" / "processed")
PATH_SPEAKER_INFO = str(PROJECT_ROOT / "data" / "raw" / "VCTK-Corpus-0.92" / "speaker-info.txt")
PATH_RAW_DATA = str(PROJECT_ROOT / "data" / "raw")
PATH_TO_MEL_FILE = str(PROJECT_ROOT / "data" / "processed")
CONFIG_PATH = str(PROJECT_ROOT / "pretrained_vocoder" / "VCTK_V1" / "config.json")
GENERATOR_PATH = str(PROJECT_ROOT / "pretrained_vocoder" / "VCTK_V1" / "generator_v1")
TEST_FILE = str(PROJECT_ROOT / "data" / "raw" / "VCTK-Corpus-0.92" / "wav48_silence_trimmed" / "p226" / "p226_001_mic1.flac")
DATAFILE_MEL_MAPPINGS = str(PROJECT_ROOT / "data" / "processed" / "mel_mapping.csv")
CSV_PATH = os.path.join(MEL_DIR, "mel_mapping.csv")
MODEL_SAVED_PATH = str(PROJECT_ROOT / "model_saved")
OUTPUTS_PATH = str(PROJECT_ROOT / "outputs")
ROOT_DIR = str(PROJECT_ROOT / "data" / "raw" / "VCTK-Corpus-0.92" / "wav48_silence_trimmed")
TXT_ROOT = str(PROJECT_ROOT / "data" / "raw" / "VCTK-Corpus-0.92" / "txt")

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
