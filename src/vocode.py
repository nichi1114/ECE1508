# vocode.py

import torch
import torchaudio
import json
from .hifigan.models import Generator
from .hifigan.env import AttrDict

def load_hifigan_vocoder(config_path, checkpoint_path, device):
    """
    Purpose
        Load a pretrained HiFi-GAN vocoder from disk.

    Inputs
        config_path     (str): Path to the HiFi-GAN JSON config file.
        checkpoint_path (str): Path to the HiFi-GAN model checkpoint (.pt).
        device          (torch.device | str): Device to load the model onto.

    Outputs
        tuple:
            generator   (Generator): HiFi-GAN model, ready for inference.
            hifi_config (AttrDict): Parsed HiFi-GAN configuration.
    """
    with open(config_path) as f:
        hifi_config = AttrDict(json.load(f))

    generator = Generator(hifi_config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    generator.remove_weight_norm()
    return generator, hifi_config

def vocode_mel(mel_numpy, vocoder, device):
    """
    Purpose
        Convert a mel spectrogram into audio waveform using a HiFi-GAN vocoder.

    Inputs
        mel_numpy (np.ndarray): Mel spectrogram array of shape [80, T] or [T, 80].
        vocoder   (Generator): Loaded HiFi-GAN model in eval mode.
        device    (torch.device | str): Device to perform inference on.

    Outputs
        torch.Tensor: 1D waveform tensor on CPU (length = samples).
    
    Raises
        ValueError: If mel_numpy does not have 80 mel channels in either axis.
    """
    if mel_numpy.shape[0] == 80:
        mel_tensor = torch.FloatTensor(mel_numpy).unsqueeze(0).to(device)  # [1, 80, T]
    elif mel_numpy.shape[1] == 80:
        mel_tensor = torch.FloatTensor(mel_numpy).unsqueeze(0).to(device).transpose(1, 2)  # [1, 80, T]
    else:
        raise ValueError(f"Invalid mel shape: {mel_numpy.shape}")

    with torch.no_grad():
        audio = vocoder(mel_tensor).squeeze().cpu()
    return audio

def save_audio(waveform, path, sampling_rate=22050):
    """
    Purpose
        Save a waveform tensor as a normalized audio file.

    Inputs
        waveform      (torch.Tensor): Audio signal of shape [C, N] or [N].
        path          (str): Output file path (.wav recommended).
        sampling_rate (int): Sampling rate in Hz (default: 22050).

    Outputs
        None (writes the audio file to disk).

    Notes
        - Automatically normalizes waveform to [-1, 1] before saving.
        - Adds a channel dimension if input is 1D.
    """
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    waveform = waveform / waveform.abs().max()
    torchaudio.save(path, waveform, sampling_rate)

