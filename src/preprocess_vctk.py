
import os
import librosa
import numpy as np
import torch
import json
import csv
from tqdm import tqdm

from .hifigan.meldataset import mel_spectrogram
from .hifigan.env import AttrDict
from .config import ROOT_DIR, CONFIG_PATH, TXT_ROOT, MEL_DIR, CSV_PATH, get_device

def process_vctk_to_mels(
    config_path: str,
    root_dir: str,
    txt_root: str,
    mel_dir: str,
    csv_path: str,
    device: torch.device | None = None,
    mic_suffix: str = "_mic1.flac",
    show_progress: bool = True,
) -> dict:
    """
    Purpose
        Process the VCTK dataset by converting `.flac` audio files into mel spectrogram `.npy` files,
        saving them to disk, and creating a CSV file mapping each mel file to its transcript.

    Inputs
        config_path   (str): Path to HiFi-GAN JSON config file containing mel parameters.
        root_dir      (str): Root directory containing speaker subfolders with `.flac` audio files.
        txt_root      (str): Root directory containing matching `.txt` transcript files.
        mel_dir       (str): Directory where generated `.npy` mel spectrograms will be stored.
        csv_path      (str): Path to output CSV file mapping mel file → transcript path → transcript text.
        device        (torch.device | None): Target device for mel computation. If None, auto-select GPU/CPU.
        mic_suffix    (str): File suffix used to select the correct microphone channel (default: "_mic1.flac").
        show_progress (bool): Whether to display a tqdm progress bar (default: True).

    Outputs
        dict:
            {
              "found"       : int,  # number of `.flac` files matching mic_suffix
              "processed"   : int,  # number of files successfully processed to mels
              "missing_txt" : int,  # number of audio files without a matching transcript
              "errors"      : int   # number of processing failures (I/O or mel extraction errors)
            }

    Notes
        - Assumes HiFi-GAN's `mel_spectrogram` function is used with parameters from `config_path`.
        - Transcript matching:
            - Example: "p225_013_mic1.flac" → "p225_013.txt"
            - Looks inside `txt_root/speaker_name/`
        - CSV format:
            mel_npy, transcription_txt_path, transcription_text
        - If transcript is missing, "N/A" is written for the path and the transcript text is left empty.
    """
    # Load HiFi-GAN mel config
    with open(config_path) as f:
        h = AttrDict(json.load(f))

    # Device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure output dir
    os.makedirs(mel_dir, exist_ok=True)

    # Collect files
    all_files = []
    for speaker in os.listdir(root_dir):
        speaker_dir = os.path.join(root_dir, speaker)
        if not os.path.isdir(speaker_dir):
            continue
        for fname in os.listdir(speaker_dir):
            if fname.endswith(mic_suffix):
                full_path = os.path.join(speaker_dir, fname)
                all_files.append((full_path, speaker))

    print(f"Found {len(all_files)} .flac files matching '{mic_suffix}'.")

    stats = {"found": len(all_files), "processed": 0, "missing_txt": 0, "errors": 0}

    # Write CSV
    with open(csv_path, mode="w", newline="", encoding="utf-8") as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(["mel_npy", "transcription_txt_path", "transcription_text"])

        iterator = tqdm(all_files, desc="Extracting mels") if show_progress else all_files

        for file_path, speaker in iterator:
            try:
                # Load audio
                y, sr = librosa.load(file_path, sr=h.sampling_rate)
                if sr != h.sampling_rate:
                    raise ValueError(f"Sample rate mismatch: expected {h.sampling_rate}, got {sr}")
                y = torch.FloatTensor(y).unsqueeze(0).to(device)

                # Compute mel
                mel = mel_spectrogram(
                    y, h.n_fft, h.num_mels, h.sampling_rate,
                    h.hop_size, h.win_size, h.fmin, h.fmax
                ).squeeze(0).cpu().numpy()

                # Save .npy
                file_id = os.path.basename(file_path).replace(".flac", "")
                mel_name = f"{speaker}_{file_id}.npy"
                mel_path = os.path.join(mel_dir, mel_name)
                np.save(mel_path, mel)

                # Transcript path (e.g., p225_013.txt from p225_013_mic1.flac)
                base_txt_id = "_".join(file_id.split("_")[:2])
                txt_path = os.path.join(txt_root, speaker, f"{base_txt_id}.txt")

                if os.path.isfile(txt_path):
                    with open(txt_path, "r", encoding="utf-8") as f:
                        transcript = f.read().strip()
                    csv_writer.writerow([mel_name, txt_path.replace("\\", "/"), transcript])
                else:
                    print(f"[WARNING] Missing transcript for {file_path}")
                    csv_writer.writerow([mel_name, "N/A", ""])
                    stats["missing_txt"] += 1

                stats["processed"] += 1

            except Exception as e:
                print(f"[ERROR] Failed {file_path}: {e}")
                stats["errors"] += 1

    return stats
