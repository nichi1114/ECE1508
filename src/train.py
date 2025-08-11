import json
import math
from collections import Counter, defaultdict
import random
import string
import numpy as np
import re
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
from torch.utils.data import Dataset, DataLoader

from .model import (
    TTS_VQVAE, WaveNetPrior, TTSSystem
)
from .config import (
    get_device, PATH_TO_MEL_FILE, CONFIG_PATH, DATAFILE_MEL_MAPPINGS,
    MODEL_SAVED_PATH, OUTPUTS_PATH
)
from .hifigan.env import AttrDict


# ------------------ Utilities ------------------

def filter_by_speakers_and_utterances(df, speaker_ids, num_utterances):
    """
    Description
        Select utterances that occur across (most) of the specified speakers, then
        randomly sample `num_utterances` shared audio_ids and return the filtered rows.

    Inputs
        df : pd.DataFrame
            Table with columns: 'speaker_id', 'audio_id', 'mel_npy', 'transcription_text'.
        speaker_ids : list[str]
            Speaker IDs to consider.
        num_utterances : int
            Number of shared utterance IDs to sample.

    Outputs
        pd.DataFrame
            Subset of `df` containing only rows for the chosen speakers and the sampled
            shared audio_ids. Raises ValueError if not enough overlap exists.
    """
    speaker_audio_dict = {
        speaker: set(df[df['speaker_id'] == speaker]['audio_id'].astype(str).tolist())
        for speaker in speaker_ids
    }
    audio_id_count = defaultdict(int)
    for audio_ids in speaker_audio_dict.values():
        for aid in audio_ids:
            audio_id_count[aid] += 1

    speaker_count = len(speaker_ids)
    required_overlap = speaker_count if speaker_count < 5 else math.floor(0.8 * speaker_count)

    qualified_audio_ids = [aid for aid, count in audio_id_count.items() if count >= required_overlap]
    if len(qualified_audio_ids) < num_utterances:
        raise ValueError(
            f"Not enough audio_ids that appear in at least {required_overlap} speakers. "
            f"Found {len(qualified_audio_ids)}, need {num_utterances}."
        )

    selected_audio_ids = random.sample(qualified_audio_ids, num_utterances)
    filtered_df = df[
        (df['speaker_id'].isin(speaker_ids)) &
        (df['audio_id'].astype(str).isin(selected_audio_ids))
    ]
    return filtered_df


def is_below_threshold(file_path, threshold=300):
    """
    Description
        Check whether a mel .npy file has a time dimension shorter than `threshold`.

    Inputs
        file_path : str
            Path to a mel spectrogram saved as a NumPy array with shape [80, T].
        threshold : int, default=300
            Maximum allowed number of frames (T).

    Outputs
        bool
            True if T < threshold, False otherwise (or False on load error).
    """
    try:
        data = np.load(file_path)
        return data.shape[1] < threshold
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return False


def tensorize_mel(mel, device):
    """
    Description
        Convert a mel array to a 1-batch tensor on the specified device.

    Inputs
        mel : np.ndarray
            Mel spectrogram with shape [80, T].
        device : torch.device | str
            Target device (e.g., 'cuda' or 'cpu').

    Outputs
        torch.Tensor
            Tensor with shape [1, 80, T] on `device`.
    """
    return torch.from_numpy(mel).unsqueeze(0).to(device)


class MelDataset(Dataset):
    """
    Description
        Minimal dataset that loads a mel spectrogram and its speaker_id from a DataFrame row.

    Inputs
        df : pd.DataFrame
            Must contain columns: 'mel_npy' (path to .npy) and 'speaker_id' (int).

    Outputs
        __getitem__ -> Tuple[torch.Tensor, torch.Tensor]
            (mel: [80, T] float32 tensor, speaker_id: scalar long tensor)
    """
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        mel = np.load(row['mel_npy'])
        mel = torch.tensor(mel, dtype=torch.float32)
        speaker_id = torch.tensor(row['speaker_id'], dtype=torch.long)
        return mel, speaker_id


def collate_fn(batch):
    """
    Description
        Pad a batch of variable-length mels to the same time length and stack speaker IDs.

    Inputs
        batch : list[Tuple[torch.Tensor, torch.Tensor]]
            Each item is (mel: [80, T_i], speaker_id: scalar).

    Outputs
        Tuple[torch.Tensor, torch.Tensor]
            (padded_mels: [B, 80, T_max], speaker_ids: [B])
    """
    mels, speaker_ids = zip(*batch)
    max_len = max(mel.shape[1] for mel in mels)
    mel_bins = mels[0].shape[0]
    padded_mels = torch.zeros(len(mels), mel_bins, max_len)
    for i, mel in enumerate(mels):
        padded_mels[i, :, :mel.shape[1]] = mel
    speaker_ids = torch.stack(speaker_ids)
    return padded_mels, speaker_ids

def compute_perplexity(indices, num_embeddings):
    """
    Purpose
        Compute the codebook perplexity and usage ratio for a set of VQ indices.

    Inputs
        indices        (torch.Tensor): VQ code indices (any shape, will be flattened).
        num_embeddings (int): Total number of embeddings in the VQ codebook.

    Outputs
        tuple:
            perplexity  (float): Effective number of codebook entries being used,
                                 computed as exp(entropy) over observed index distribution.
            usage_ratio (float): Fraction of codebook entries that appear in `indices`.

    Notes
        - Higher perplexity → more diverse code usage.
        - Usage ratio = (# unique codes) / num_embeddings.
    """
    indices_flat = indices.flatten()
    unique, counts = torch.unique(indices_flat, return_counts=True)
    probs = counts.float() / counts.sum()
    entropy = -(probs * torch.log(probs + 1e-10)).sum()
    perplexity = torch.exp(entropy)
    usage_ratio = len(unique) / num_embeddings
    return perplexity.item(), usage_ratio

def evaluate_vqvae(vqvae, dataloader, device):
    """
    Purpose
        Evaluate a VQ-VAE model on a validation dataset, reporting loss, perplexity, and codebook usage.

    Inputs
        vqvae      (nn.Module): Trained VQ-VAE model.
        dataloader (DataLoader): Provides batches of (mels, speaker_ids).
        device     (torch.device | str): Device to run evaluation on.

    Outputs
        dict:
            {
              'val_loss'      : float,  # mean total loss over validation set
              'perplexity'    : float,  # mean codebook perplexity
              'codebook_usage': float   # mean fraction of codebook entries used
            }

    Notes
        - Assumes vqvae(mels, speaker_ids) returns a dict with:
            'total_loss', 'encoding_indices', and `vqvae.vq.num_embeddings` exists.
        - No gradients are computed during evaluation.
    """
    vqvae.eval()
    total_val_loss = 0
    total_perplexity = 0
    total_usage = 0
    with torch.no_grad():
        for mels, speaker_ids in dataloader:
            mels, speaker_ids = mels.to(device), speaker_ids.to(device)
            out = vqvae(mels, speaker_ids)
            total_val_loss += out['total_loss'].item()

            perplexity, usage = compute_perplexity(out['encoding_indices'], vqvae.vq.num_embeddings)
            total_perplexity += perplexity
            total_usage += usage

    n_batches = len(dataloader)
    return {
        'val_loss': total_val_loss / n_batches,
        'perplexity': total_perplexity / n_batches,
        'codebook_usage': total_usage / n_batches
    }

def train_vq_vae(
    vqvae, mel_train_loader, optimizer, epochs, device, *,
    average: bool = False, print_every: int = 1,
    val_loader=None
):
    """
    Purpose
        Train a VQ-VAE model on mel spectrograms and optional speaker IDs, 
        tracking total, reconstruction, and VQ losses per epoch. Optionally evaluate on validation data.

    Inputs
        vqvae           (nn.Module): VQ-VAE model to train.
        mel_train_loader(DataLoader): Provides batches of (mels, speaker_ids) for training.
        optimizer       (torch.optim.Optimizer): Optimizer for model parameters.
        epochs          (int): Number of epochs to train.
        device          (torch.device | str): Target device for training.
        average         (bool): If True, store/print average losses per epoch. If False, store sums. (default: False)
        print_every     (int): How often (in epochs) to print progress. (default: 1)
        val_loader      (DataLoader | None): If provided, runs `evaluate_vqvae()` each epoch.

    Outputs
        dict:
            {
              'total_loss'   : list[float],  # per-epoch train total loss
              'recon_loss'   : list[float],  # per-epoch reconstruction loss
              'vq_loss'      : list[float],  # per-epoch vector quantization loss
              'val_loss'     : list[float],  # per-epoch validation loss (empty if no val_loader)
              'perplexity'   : list[float],  # per-epoch validation perplexity
              'codebook_usage': list[float]  # per-epoch validation codebook usage
            }

    Notes
        - Assumes vqvae(mels, speaker_ids) returns a dict with keys:
            'total_loss', 'recon_loss', 'vq_loss', 'encoding_indices'.
        - If `val_loader` is provided, validation metrics are appended each epoch.
    """
    history = {
        'total_loss': [], 'recon_loss': [], 'vq_loss': [],
        'val_loss': [], 'perplexity': [], 'codebook_usage': []
    }

    for epoch in range(epochs):
        vqvae.train()
        total_loss = recon_loss_total = vq_loss_total = 0.0
        n_batches = 0

        for mels, speaker_ids in mel_train_loader:
            mels, speaker_ids = mels.to(device), speaker_ids.to(device)

            out = vqvae(mels, speaker_ids)
            loss, rec, vq = out['total_loss'], out['recon_loss'], out['vq_loss']

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach())
            recon_loss_total += float(rec.detach())
            vq_loss_total += float(vq.detach())
            n_batches += 1

        if average and n_batches:
            total_loss /= n_batches
            recon_loss_total /= n_batches
            vq_loss_total /= n_batches

        # save train metrics
        history['total_loss'].append(total_loss)
        history['recon_loss'].append(recon_loss_total)
        history['vq_loss'].append(vq_loss_total)

        # optional eval
        if val_loader is not None:
            eval_metrics = evaluate_vqvae(vqvae, val_loader, device)
            history['val_loss'].append(eval_metrics['val_loss'])
            history['perplexity'].append(eval_metrics['perplexity'])
            history['codebook_usage'].append(eval_metrics['codebook_usage'])
            if (epoch + 1) % print_every == 0:
                print(
                    f"Epoch [{epoch+1}/{epochs}] "
                    f"Train: total={total_loss:.3f} recon={recon_loss_total:.3f} vq={vq_loss_total:.3f} | "
                    f"Val: loss={eval_metrics['val_loss']:.3f} "
                    f"ppl={eval_metrics['perplexity']:.3f} usage={eval_metrics['codebook_usage']:.3f}"
                )
        else:
            if (epoch + 1) % print_every == 0:
                print(
                    f"Epoch [{epoch+1}/{epochs}]  "
                    f"Total Loss: {total_loss:.3f}  Recon Loss: {recon_loss_total:.3f}  VQ Loss: {vq_loss_total:.3f}"
                )
    return history

def tokenize_words(df, text_col="transcription_text", min_freq=1):
    """
    Description
        Build a simple word-level vocabulary from a DataFrame column and tokenize each text.

    Inputs
        df : pd.DataFrame
            Must contain a text column (default 'transcription_text').
        text_col : str, default='transcription_text'
            Column name with raw text.
        min_freq : int, default=1
            Minimum frequency for a word to be included in the vocab.

    Outputs
        Tuple[dict, list[torch.Tensor], int, int]
            (vocab: {token->idx} with <pad>=0, <unk>=1,
             tokenized_texts: list of LongTensor token sequences,
             PAD_IDX: int,
             UNK_IDX: int)
    """
    texts = df[text_col].fillna("").astype(str)
    translator = str.maketrans('', '', string.punctuation)
    counter = Counter()
    cleaned_texts = []
    for text in texts:
        cleaned = text.translate(translator).lower()
        words = cleaned.split()
        counter.update(words)
        cleaned_texts.append(words)

    vocab = {'<pad>': 0, '<unk>': 1}
    idx = 2
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1

    PAD_IDX = vocab['<pad>']
    UNK_IDX = vocab['<unk>']

    tokenized_texts = []
    for words in cleaned_texts:
        tokens = [vocab.get(word, UNK_IDX) for word in words]
        tokenized_texts.append(torch.tensor(tokens, dtype=torch.long))

    return vocab, tokenized_texts, PAD_IDX, UNK_IDX


def validate_and_tokenize(input_str, vocab):
    """
    Description
        Validate that all words in `input_str` exist in `vocab` and return their token IDs.

    Inputs
        input_str : str
            Raw input sentence.
        vocab : dict[str, int]
            Token dictionary containing at least <pad> and <unk>.

    Outputs
        Tuple[bool, Optional[list[int]]]
            (ok, tokens). If any unknown words, returns (False, None) and logs them.
    """
    processed = re.sub(r'[^\w\s]', '', input_str.lower()).strip()
    words = processed.split()
    unknown_words = [word for word in words if word not in vocab]
    if unknown_words:
        print(f"Not acceptable: unknown words: {unknown_words}")
        return False, None
    tokenized = [vocab[word] for word in words]
    return True, tokenized


class InputDataset(Dataset):
    """
    Description
        Precomputes VQ-VAE discrete code sequences for each mel and pairs them with
        tokenized transcript and speaker_id for WaveNet prior training.

    Inputs
        df : pd.DataFrame
            Must contain 'mel_npy', 'speaker_id', 'transcription_text'.
        vocab : dict[str, int]
            Vocabulary mapping for tokenization.
        vqvae : TTS_VQVAE
            Trained/initialized VQ-VAE used to extract code indices.
        device : torch.device | str
            Device for VQ-VAE inference.

    Outputs
        __getitem__ -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            (
              text_tokens: [T_text] long,
              speaker_id: scalar long,
              latent_indices: [T_code] long  (flattened from [1, T_code])
            )
    """
    def __init__(self, df, vocab, vqvae: TTS_VQVAE, device):
        self.texts = df['transcription_text'].tolist()
        self.speaker_ids = df['speaker_id'].tolist()
        self.vocab = vocab
        self.latent_indices = []
        vqvae = vqvae.eval().to(device)
        with torch.no_grad():
            for mel_path in df['mel_npy']:
                mel = torch.tensor(np.load(mel_path), dtype=torch.float32).unsqueeze(0).to(device)
                _, encoding_indices = vqvae.reconstruct(mel, torch.tensor([0], device=device))
                self.latent_indices.append(encoding_indices.squeeze(0).cpu())

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        _, tokenized = validate_and_tokenize(self.texts[idx], self.vocab)
        tokenized = torch.tensor(tokenized, dtype=torch.long)
        speaker_id = torch.tensor(self.speaker_ids[idx], dtype=torch.long)
        latent_indices = self.latent_indices[idx]
        return tokenized, speaker_id, latent_indices


def train_wavenet(model, dataloader, num_embeddings, num_epochs, device, lr=1e-3, pad_token=0):
    """
    Description
        Train the WaveNet prior to predict VQ code indices conditioned on text and speaker.

    Inputs
        model : WaveNetPrior
            The prior model to train.
        dataloader : torch.utils.data.DataLoader
            Yields (text_tokens_padded, speaker_ids, latent_indices_padded).
        num_embeddings : int
            Size of the VQ codebook (unused here but informative).
        num_epochs : int
            Number of training epochs.
        device : torch.device | str
            Target device.
        lr : float, default=1e-3
            Learning rate for Adam optimizer.
        pad_token : int, default=0
            Index to ignore in cross-entropy loss.

    Outputs
        list[float]
            Per-epoch average training loss history.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history = []
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for batch in dataloader:
            text_padded, speaker_ids, latent_padded = batch
            latent_indices = latent_padded.to(device)
            text_tokens = text_padded.to(device)
            speaker_ids = speaker_ids.to(device)

            logits = model(latent_indices, text_tokens, speaker_ids)
            loss = F.cross_entropy(logits, latent_indices, ignore_index=pad_token)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_loss:.4f}")
        loss_history.append(avg_loss)
    return loss_history
