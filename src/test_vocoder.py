import os
import torch
import numpy as np
import soundfile as sf
import json
from tqdm import tqdm
from torch.utils.data import Dataset
import multiprocessing

from hifigan.models import Generator
from hifigan.env import AttrDict

from config import MEL_TRAINING_GENERATED_DIR, MEL_DIR, MEL_EVAL_GENERATED_DIR

# --- Config ---
CONFIG_PATH = "./pretrained_vocoder/VCTK_V1/config.json"
CHECKPOINT_PATH = "./pretrained_vocoder/VCTK_V1/generator_v1"
OUTPUT_DIR = "./outputs/test_vocoder"

device = torch.device("cpu")
generator = None
h = None

# --- Dataset ---
class MelDataset(Dataset):
    def __init__(self, mel_dir):
        self.files = [f for f in os.listdir(mel_dir) if f.endswith(".npy")]
        self.mel_dir = mel_dir

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        mel = np.load(os.path.join(self.mel_dir, fname))  # shape (T, 80) or (80, T)
        return fname, mel

# --- Worker Init ---
def init_worker():
    global generator, h
    with open(CONFIG_PATH) as f:
        h = AttrDict(json.load(f))

    generator = Generator(h).to(device)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    generator.load_state_dict(checkpoint['generator'])
    generator.eval()

# --- Worker Task ---
def process_one(task):
    global generator, h
    fname, mel = task

    # Check and correct mel shape
    if mel.shape[0] == 80:
        mel_tensor = torch.FloatTensor(mel).unsqueeze(0).to(device)  # (1, 80, T)
    elif mel.shape[1] == 80:
        mel_tensor = torch.FloatTensor(mel).unsqueeze(0).to(device).transpose(1, 2)  # (1, 80, T)
    else:
        raise ValueError(f"Unexpected mel shape {mel.shape} for {fname}")

    with torch.no_grad():
        audio = generator(mel_tensor).squeeze().cpu().numpy()

    out_path = os.path.join(OUTPUT_DIR, fname.replace(".npy", ".wav"))
    sf.write(out_path, audio, h.sampling_rate)
    return fname

# --- Main ---
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dataset = MelDataset(MEL_TRAINING_GENERATED_DIR)

    print(f"🔧 Running on CPU with {os.cpu_count()} parallel workers")

    tasks = [(fname, mel) for fname, mel in dataset]

    with multiprocessing.Pool(processes=os.cpu_count(), initializer=init_worker) as pool:
        for _ in tqdm(pool.imap_unordered(process_one, tasks), total=len(tasks), desc="Saving audio"):
            pass

    print("All audio files saved.")

if __name__ == '__main__':
    multiprocessing.set_start_method("spawn", force=True)
    main()