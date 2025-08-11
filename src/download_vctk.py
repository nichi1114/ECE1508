# This script is meant to download the raw data. ensure the data/raw path is kept.

import ssl
from torchaudio.datasets import VCTK_092

# Disable SSL verification (for machine's cert issue)
ssl._create_default_https_context = ssl._create_unverified_context

def download_vctk(root="./data/raw"):
    """
    Purpose
        Download the VCTK_092 dataset and store it in the specified directory.
        This function uses torchaudio's built-in VCTK_092 dataset class.

    Inputs
        root (str): Path to the directory where the dataset will be stored.
                    Default is "./data/raw". Directory will be created if missing.

    Outputs
        None
        (Logs dataset download progress and prints total number of utterances upon completion.)

    Notes
        - SSL verification is disabled in this script to avoid certificate issues.
        - The dataset will be downloaded in `root` if it doesn't already exist.
        - Uses `torchaudio.datasets.VCTK_092` for downloading and verifying files.
    """
    print("Downloading VCTK dataset...")
    dataset = VCTK_092(root=root, download=True)
    print(f"Downloaded {len(dataset)} utterances.")

if __name__ == "__main__":
    download_vctk()