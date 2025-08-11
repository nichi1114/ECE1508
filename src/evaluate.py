import os
import json
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .model import TTSSystem
# ----------------------------- Helpers -----------------------------

def _ensure_device(raw_dev) -> torch.device:
    """Normalize device value from get_device() into a torch.device."""
    return raw_dev if isinstance(raw_dev, torch.device) else torch.device(raw_dev)


def _load_vocab_if_exists(model_dir: str) -> Dict[str, int]:
    """Try to load vocab.json if present (used only for --stage prior)."""
    path = os.path.join(model_dir, "vocab.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


def _words_to_tokens(text: str, vocab: Dict[str, int]) -> List[int]:
    """Map whitespace-split, lower-cased words to vocab ids (UNK if missing)."""
    if not vocab:
        return []
    unk = vocab.get("<unk>", 1)
    return [vocab.get(w, unk) for w in text.lower().split()]


def _ensure_mel_80xT(mel: np.ndarray) -> np.ndarray:
    """Return mel shaped [80, T]."""
    if mel.ndim != 2:
        raise ValueError(f"mel must be 2-D, got {mel.shape}")
    if mel.shape[0] == 80:
        return mel
    if mel.shape[1] == 80:
        return mel.T
    raise ValueError(f"Invalid mel shape for 80-bin mel: {mel.shape}")


# --------- MFCC + DTW (implemented from mel, no external deps) ---------

def _dct_basis(n_mels: int, n_coeffs: int) -> np.ndarray:
    """
    Create a DCT-II basis matrix for MFCC-like cepstra from log-mel.
    Returns shape [n_coeffs, n_mels].
    """
    # Orthonormal-ish scaling is not critical for relative comparisons.
    m = np.arange(n_mels)[None, :]
    k = np.arange(n_coeffs)[:, None]
    basis = np.cos(np.pi * (m + 0.5) * k / n_mels)
    # Common to drop C0 later for MCD
    return basis.astype(np.float32)


def mel_to_mfcc(mel_80xT: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
    """
    Description
        Compute MFCC-like cepstra from an 80xT mel by applying log() and DCT-II.

    Inputs
        mel_80xT : np.ndarray
            Mel spectrogram shaped [80, T].
        n_mfcc : int
            Number of coefficients to keep (including C0).

    Outputs
        np.ndarray
            MFCC array shaped [n_mfcc, T].
    """
    mel = np.maximum(mel_80xT, 1e-8)
    log_mel = np.log(mel)  # [80, T]
    B = _dct_basis(n_mels=log_mel.shape[0], n_coeffs=n_mfcc)  # [n_mfcc, 80]
    mfcc = B @ log_mel  # [n_mfcc, T]
    return mfcc


def _dtw_path(X: np.ndarray, Y: np.ndarray) -> List[Tuple[int, int]]:
    """
    Description
        Classic DTW alignment path between frame sequences X and Y.

    Inputs
        X : np.ndarray
            Shape [D, Tx] — reference sequence (e.g., MFCC without C0).
        Y : np.ndarray
            Shape [D, Ty] — test sequence.

    Outputs
        path : List[(i, j)]
            Monotonic alignment indices over frames.
    """
    # Euclidean frame distance
    def frame_dist(i, j):
        diff = X[:, i] - Y[:, j]
        return float(np.sqrt(np.dot(diff, diff)))

    Tx, Ty = X.shape[1], Y.shape[1]
    cost = np.full((Tx + 1, Ty + 1), np.inf, dtype=np.float64)
    cost[0, 0] = 0.0

    for i in range(1, Tx + 1):
        for j in range(1, Ty + 1):
            d = frame_dist(i - 1, j - 1)
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])

    # backtrack
    i, j = Tx, Ty
    path = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        steps = [
            (cost[i - 1, j - 1], i - 1, j - 1),
            (cost[i - 1, j], i - 1, j),
            (cost[i, j - 1], i, j - 1),
        ]
        _, i, j = min(steps, key=lambda x: x[0])
    path.reverse()
    return path


def mcd_and_cosine(ref_mel: np.ndarray, test_mel: np.ndarray) -> Tuple[float, float]:
    """
    Description
        Compute MCD (dB) and average cosine similarity after DTW alignment,
        working from mel-spectrograms (80 x T).

    Inputs
        ref_mel : np.ndarray
            Ground-truth mel [80, T_ref].
        test_mel : np.ndarray
            Model mel [80, T_test].

    Outputs
        (mcd_db, mean_cosine)
            mcd_db : float — Mel Cepstral Distortion in dB (lower is better).
            mean_cosine : float — averaged cosine similarity (higher is better).
    """
    ref = _ensure_mel_80xT(ref_mel)
    est = _ensure_mel_80xT(test_mel)

    # MFCCs
    ref_mfcc = mel_to_mfcc(ref, n_mfcc=13)  # [13, T]
    est_mfcc = mel_to_mfcc(est, n_mfcc=13)

    # Drop C0 for MCD (use 12 dims)
    ref_c = ref_mfcc[1:, :]
    est_c = est_mfcc[1:, :]

    # Align with DTW
    path = _dtw_path(ref_c, est_c)
    if not path:
        return float("nan"), float("nan")

    # Per-frame Euclidean distance (for MCD) and cosine
    dists = []
    cosines = []
    for i, j in path:
        a = ref_c[:, i]
        b = est_c[:, j]
        dists.append(np.linalg.norm(a - b))
        denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
        cosines.append(float(np.dot(a, b) / denom))

    # MCD scaling: (10 / ln 10) * sqrt(2) * mean ||c_ref - c_est||
    mcd_const = (10.0 / np.log(10.0)) * np.sqrt(2.0)
    mcd_db = float(mcd_const * (np.mean(dists) if dists else np.nan))
    mean_cosine = float(np.mean(cosines) if cosines else np.nan)
    return mcd_db, mean_cosine


# ----------------------------- Evaluation -----------------------------

def eval_reconstruction(system: TTSSystem,
                        df: pd.DataFrame,
                        speaker2idx: Dict[str, int],
                        device: torch.device,
                        max_items: int = None) -> pd.DataFrame:
    """
    Description
        Evaluate Stage-1 (VQ-VAE) by reconstructing each mel and comparing it
        to the ground truth using MCD and cosine similarity.

    Inputs
        system : TTSSystem
            Loaded system with trained VQ-VAE (vocoder not required).
        df : pd.DataFrame
            Must contain columns: ['mel_npy', 'speaker_id'] where speaker_id is original string ID.
        speaker2idx : Dict[str, int]
            Mapping from speaker string to numeric ID used during training.
        device : torch.device
            Target device.
        max_items : Optional[int]
            Limit number of items for a quick run.

    Outputs
        pd.DataFrame
            Per-utterance rows with columns: ['mel_npy', 'speaker_id', 'mcd', 'cosine'].
    """
    rows = []
    items = df if max_items is None else df.iloc[:max_items]
    system.vqvae.eval()

    for _, row in items.iterrows():
        mel = np.load(row["mel_npy"])
        mel_80xT = _ensure_mel_80xT(mel)
        sid = speaker2idx[row["speaker_id"]]

        mel_tensor = torch.from_numpy(mel_80xT).unsqueeze(0).to(device)
        speaker_ids = torch.tensor([sid], device=device)

        with torch.no_grad():
            mel_hat, _ = system.vqvae.reconstruct(mel_tensor, speaker_ids)
        recon = mel_hat.squeeze(0).detach().cpu().numpy()
        recon_80xT = _ensure_mel_80xT(recon)

        mcd_db, cos_sim = mcd_and_cosine(mel_80xT, recon_80xT)
        rows.append({
            "mel_npy": row["mel_npy"],
            "speaker_id": row["speaker_id"],
            "mcd": mcd_db,
            "cosine": cos_sim
        })

    return pd.DataFrame(rows)


def eval_prior(system: TTSSystem,
               df: pd.DataFrame,
               speaker2idx: Dict[str, int],
               vocab: Dict[str, int],
               seconds_per_index: float,
               max_latent_len: int,
               temperature: float,
               device: torch.device,
               max_items: int = None) -> pd.DataFrame:
    """
    Description
        Evaluate Stage-2 (WaveNet prior) by sampling codes from text, decoding
        to a mel, and comparing to the ground truth with MCD/cosine.

    Inputs
        system : TTSSystem
        df : pd.DataFrame
            Requires columns: ['mel_npy', 'speaker_id', 'transcription_text'].
        speaker2idx : Dict[str, int]
        vocab : Dict[str, int]
        seconds_per_index : float
            Derived from training metadata.
        max_latent_len : int
            Training-time maximum latent length (clamp).
        temperature : float
            Sampling temperature for the prior.
        device : torch.device
        max_items : Optional[int]

    Outputs
        pd.DataFrame
            Per-utterance metrics like eval_reconstruction().
    """
    rows = []
    items = df if max_items is None else df.iloc[:max_items]
    system.vqvae.eval()
    system.wavenet.eval()

    for _, row in items.iterrows():
        mel = np.load(row["mel_npy"])
        mel_80xT = _ensure_mel_80xT(mel)
        sid = speaker2idx[row["speaker_id"]]

        tokens = _words_to_tokens(str(row.get("transcription_text", "")), vocab)
        if not tokens:
            # Skip if we cannot tokenize
            continue

        text_tokens = torch.tensor([tokens], dtype=torch.long, device=device)
        speaker_ids = torch.tensor([sid], device=device)

        # Choose length to match reference duration (roughly)
        Tref = mel_80xT.shape[1]
        target_seconds = Tref * seconds_per_index
        seq_len = int(round(target_seconds / seconds_per_index))
        seq_len = max(1, min(seq_len, max_latent_len))

        with torch.no_grad():
            latent_indices = system.sample_prior(
                text_tokens=text_tokens,
                speaker_ids=speaker_ids,
                seq_len=seq_len,
                temperature=temperature
            )
            mel_hat = system.tokens_to_mel(latent_indices, speaker_ids)

        gen = mel_hat.squeeze(0).detach().cpu().numpy()
        gen_80xT = _ensure_mel_80xT(gen)

        mcd_db, cos_sim = mcd_and_cosine(mel_80xT, gen_80xT)
        rows.append({
            "mel_npy": row["mel_npy"],
            "speaker_id": row["speaker_id"],
            "mcd": mcd_db,
            "cosine": cos_sim
        })

    return pd.DataFrame(rows)


def _summarize_and_save(results_df: pd.DataFrame, csv_path: str, header: str) -> None:
    """
    Description
        Save per-utterance metrics to CSV and print a short summary.

    Inputs
        results : pd.DataFrame
            Must include columns ['mcd', 'cosine'].
        out_csv : str
            Destination CSV path.
        title : str
            Label printed above the summary block.

    Outputs
        None
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    results_df.to_csv(csv_path, index=False)

    mcd_mean = float(results_df["mcd"].mean())
    mcd_std  = float(results_df["mcd"].std(ddof=0))
    cos_mean = float(results_df["cosine"].mean())
    cos_std  = float(results_df["cosine"].std(ddof=0))

    print(header)
    print("-" * len(header))
    print(f"N samples: {len(results_df)}")
    print(f"MCD (dB): mean={mcd_mean:.3f}, std={mcd_std:.3f}")
    print(f"Cosine similarity: mean={cos_mean:.4f}, std={cos_std:.4f}")
    print(f"Per-utterance CSV: {csv_path}\n")
    return
