import os
import json
import wave
import numpy as np
import torch
import matplotlib.pyplot as plt
from .model import TTSSystem
from .vocode import load_hifigan_vocoder, vocode_mel, save_audio
from .config import (
    get_device, MEL_DIR, CONFIG_PATH, GENERATOR_PATH,
    MODEL_SAVED_PATH, OUTPUTS_PATH
)


# ---------- small utils ----------
def load_vocab(vocab_path):
    """
    Description
        Load a token -> id vocabulary from a JSON file.

    Inputs
        vocab_path : str
            Path to vocab.json produced during training.

    Outputs
        dict
            Mapping from token (str) to integer id.
    """
    with open(vocab_path, "r") as f:
        return json.load(f)


def _ensure_device(raw_dev):
    """
    Description
        Normalize a device specification into a torch.device.

    Inputs
        raw_dev : Union[str, torch.device]
            A device string (e.g., "cuda", "cpu") or torch.device.

    Outputs
        torch.device
            Normalized device object.
    """
    return raw_dev if isinstance(raw_dev, torch.device) else torch.device(raw_dev)


def plot_and_save_mel(mel_np, title, out_png):
    """
    Description
        Plot a mel-spectrogram and save it to disk.

    Inputs
        mel_np : np.ndarray
            Mel array shaped [80, T] or [T, 80].
        title : str
            Title for the figure.
        out_png : str
            Output file path for the PNG.

    Outputs
        None
            Saves a PNG to out_png.
    """
    plt.figure(figsize=(10, 4))
    plt.imshow(mel_np, aspect="auto", origin="lower", interpolation="none")
    plt.title(title)
    plt.xlabel("Time Frames")
    plt.ylabel("Mel Frequency Bins")
    plt.colorbar(label="Amplitude")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png)
    plt.close()


# ---------- convert seconds -> seq_len ----------
def seconds_to_seq_len(cfg: dict, target_seconds: float) -> int:
    """
    Description
        Convert desired audio duration (seconds) into WaveNet code sequence length,
        using metadata saved at train time (seconds_per_index or hop/stride info).

    Inputs
        cfg : dict
            Full config dictionary loaded from config.json (must include "metadata").
        target_seconds : float
            Desired output duration in seconds.

    Outputs
        int
            Integer length of the discrete code sequence to generate.
    """
    md = cfg.get("metadata", {})

    # Use saved seconds_per_index if present
    spi = md.get("seconds_per_index", None)
    if spi is None:
        decoder_stride = md.get("decoder_stride")
        hop_size = md.get("hop_size")
        sr = md.get("sampling_rate")
        if None in (decoder_stride, hop_size, sr):
            raise ValueError("Missing timing metadata in config.json.")
        spi = (decoder_stride * hop_size) / float(sr)

    seq_len = max(1, int(round(target_seconds / float(spi))))

    # Clamp to training max if available
    max_latent_len = md.get("max_latent_length", None)
    if max_latent_len is not None and seq_len > max_latent_len:
        print(f"Clamping seq_len from {seq_len} to max_latent_length={max_latent_len}")
        seq_len = max_latent_len

    return seq_len


# ---------- stage-1 reconstruction ----------
@torch.no_grad()
def generate_stage_1(mel_path, system: TTSSystem, sampling_rate, speaker_name, output_dir, speaker2idx, device):
    """
    Description
        Reconstruct an input mel through the trained VQ-VAE (stage-1) and vocode to audio.

    Inputs
        mel_path : str
            Path to input mel .npy file.
        system : TTSSystem
            Loaded system with VQ-VAE (and optional vocoder).
        sampling_rate : int
            Target sampling rate for the output waveform.
        speaker_name : str
            Speaker key used to look up numeric speaker id.
        output_dir : str
            Directory to write PNG/NPY/WAV outputs.
        speaker2idx : dict
            Mapping from speaker name to numeric id.
        device : torch.device
            Target device.

    Outputs
        None
            Writes reconstructed mel (PNG/NPY) and audio (WAV) to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    file_name = os.path.basename(mel_path).replace(".npy", "")

    mel_np = np.load(mel_path)
    mel_tensor = torch.from_numpy(mel_np).unsqueeze(0).to(device)
    speaker_ids = torch.tensor([speaker2idx[speaker_name]], device=device)

    orig_png = os.path.join(output_dir, f"{speaker_name}_{file_name}_original_mel.png")
    plot_and_save_mel(mel_np, f"Original Mel: {file_name}", orig_png)
    print(f"Saved original mel spectrogram to {orig_png}")

    system.vqvae.eval()
    mel_hat, _ = system.vqvae.reconstruct(mel_tensor, speaker_ids)
    recon_mel = mel_hat.squeeze(0).cpu().numpy()

    recon_png = os.path.join(output_dir, f"{speaker_name}_{file_name}_recon_mel.png")
    plot_and_save_mel(recon_mel, f"Reconstructed Mel: {file_name}", recon_png)
    print(f"Saved reconstructed mel spectrogram to {recon_png}")

    recon_npy = os.path.join(output_dir, f"{speaker_name}_{file_name}_recon_mel.npy")
    np.save(recon_npy, recon_mel)
    print(f"Saved reconstructed mel as .npy to {recon_npy}")

    if recon_mel.shape[0] != 80:
        print(f"Transposing recon mel from {recon_mel.shape}")
        recon_mel = recon_mel.T

    if system.vocoder is None:
        vocoder, _ = load_hifigan_vocoder(CONFIG_PATH, GENERATOR_PATH, device)
        waveform = vocode_mel(recon_mel, vocoder, device)
    else:
        waveform = system.mel_to_audio(
            torch.from_numpy(recon_mel).unsqueeze(0).to(device)
        ).squeeze(0).cpu().numpy()

    # Ensure waveform is a tensor
    if isinstance(waveform, np.ndarray):
        waveform = torch.from_numpy(waveform)

    wav_path = os.path.join(output_dir, f"{speaker_name}_{file_name}_recon.wav")
    save_audio(waveform, wav_path, sampling_rate=sampling_rate)
    print(f"Saved vocoded audio to {wav_path}")


# ---------- text → codes → mel → wav ----------
@torch.no_grad()
def synthesize_from_text(system: TTSSystem,
                         text_tokens: torch.Tensor,
                         speaker_names,
                         speaker2idx: dict,
                         max_latent_length: float,
                         seconds_per_index: float,
                         target_seconds: float,
                         temperature: float,
                         device: torch.device):
    """
    Description
        Run the full pipeline (WaveNet prior → VQ-VAE decoder → vocoder) to synthesize
        audio from tokenized text for one or more speakers.

    Inputs
        system : TTSSystem
            Loaded system with VQ-VAE and WaveNet prior (vocoder attached or attachable).
        text_tokens : torch.Tensor
            Tensor of shape [1, L] with tokenized text ids.
        speaker_names : List[str]
            Speaker names to generate for.
        speaker2idx : dict
            Mapping from speaker name to numeric id.
        max_latent_length : int
            Maximum code sequence length seen during training (for clamping).
        seconds_per_index : float
            Seconds represented by one discrete code step.
        target_seconds : float
            Desired output duration.
        temperature : float
            Sampling temperature for the prior.
        device : torch.device
            Target device.

    Outputs
        None
            Writes mel PNG/NPY and WAV files to OUTPUTS_PATH for each speaker.
    """
    if system.vocoder is None:
        vocoder, hifi_cfg = load_hifigan_vocoder(CONFIG_PATH, GENERATOR_PATH, device)
        system.vocoder = vocoder
        system.vocoder_sr = int(hifi_cfg.sampling_rate)

    seq_len = round(target_seconds / seconds_per_index)
    seq_len = min(seq_len, max_latent_length)
    print(f"Using seq_len={seq_len} for target_seconds={target_seconds:.3f} "
          f"(seconds_per_index={seconds_per_index:.6f})")

    for spk in speaker_names:
        sid = speaker2idx[spk]
        speaker_ids = torch.tensor([sid], device=device)

        latent_indices = system.sample_prior(
            text_tokens=text_tokens,
            speaker_ids=speaker_ids,
            seq_len=seq_len,
            temperature=temperature
        )

        mel_hat = system.tokens_to_mel(latent_indices, speaker_ids)
        mel_np = mel_hat.squeeze(0).cpu().numpy()

        # Fix mel shape if needed
        if mel_np.shape[0] != 80:
            print(f"Transposing mel from {mel_np.shape}")
            mel_np = mel_np.T

        # Clamp max length if training max exists
        max_T = 2000
        if mel_np.shape[1] > max_T:
            print(f"Clamping mel length from {mel_np.shape[1]} to {max_T}")
            mel_np = mel_np[:, :max_T]

        os.makedirs(OUTPUTS_PATH, exist_ok=True)
        npy_path = os.path.join(OUTPUTS_PATH, f"{spk}_generated_mel.npy")
        np.save(npy_path, mel_np)
        print(f"Saved mel as .npy to: {npy_path}")

        png_path = os.path.join(OUTPUTS_PATH, f"{spk}_generated_mel.png")
        plot_and_save_mel(mel_np, f"Mel Spectrogram - Speaker {spk}", png_path)
        print(f"Saved spectrogram to: {png_path}")

        audio = system.mel_to_audio(torch.from_numpy(mel_np).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
        audio_norm = np.int16(audio / np.max(np.abs(audio) + 1e-8) * 32767)
        wav_path = os.path.join(OUTPUTS_PATH, f"{spk}_generated.wav")
        with wave.open(wav_path, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(system.vocoder_sr if system.vocoder_sr else 22050)
            wf.writeframes(audio_norm.tobytes())
        print(f"Saved vocoded audio to: {wav_path}")
