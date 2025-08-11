import os
import json
import math
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hifigan.env import AttrDict
from .hifigan.models import Generator


# =========================
# Core building blocks
# =========================

class Encoder(nn.Module):
    """
    Description
        Convolutional encoder that downsamples mel-spectrograms along time and
        projects to a latent feature space for vector quantization.

    Inputs (to __init__)
        in_channels : int, default=80
            Number of mel bins in the input.
        hidden_channels : int, default=256
            Channels used inside the conv stack.
        latent_dim : int, default=128
            Output latent channel dimension.
        num_layers : int, default=4
            Number of strided Conv1d layers (stride=2) for temporal downsampling.

    Outputs / Attributes
        conv_stack : nn.Sequential
            Strided Conv1d + ReLU layers.
        to_latent : nn.Conv1d
            1x1 projection to latent_dim.
    """
    def __init__(self, in_channels=80, hidden_channels=256, latent_dim=128, num_layers=4):
        super().__init__()
        layers = []
        channels = in_channels
        for _ in range(num_layers):
            layers.append(nn.Conv1d(channels, hidden_channels, kernel_size=4, stride=2, padding=1))
            layers.append(nn.ReLU())
            channels = hidden_channels
        self.conv_stack = nn.Sequential(*layers)
        self.to_latent = nn.Conv1d(channels, latent_dim, kernel_size=1)

    def forward(self, x):
        """
        Description
            Encode mel-spectrograms to latent features.

        Inputs
            x : torch.Tensor
                Shape [B, mel_bins, T].

        Outputs
            torch.Tensor
                Latent features z of shape [B, latent_dim, T'] (T' < T due to downsampling).
        """
        z = self.conv_stack(x)           # [B, hidden_channels, T']
        z = self.to_latent(z)            # [B, latent_dim, T']
        return z


class VectorQuantizer(nn.Module):
    """
    Description
        Standard VQ layer: maps continuous latents to nearest entries in a learnable
        codebook, with straight-through estimation and VQ/commitment losses.

    Inputs (to __init__)
        num_embeddings : int, default=512
            Number of codebook entries.
        embedding_dim : int, default=128
            Dimensionality of each code vector.
        commitment_cost : float, default=0.25
            Weight on commitment loss term.

    Outputs / Attributes
        embedding : nn.Embedding
            Codebook of shape [num_embeddings, embedding_dim].
    """
    def __init__(self, num_embeddings=512, embedding_dim=128, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1 / self.num_embeddings, 1 / self.num_embeddings)

    def forward(self, u):
        """
        Description
            Quantize encoder outputs to nearest codebook entries and compute VQ losses.

        Inputs
            u : torch.Tensor
                Encoder features of shape [B, D, T].

        Outputs
            dict
                {
                  "u": torch.Tensor,                 # original encoder output [B, D, T]
                  "z": torch.Tensor,                 # straight-through quantized latents [B, D, T]
                  "vq_loss": torch.Tensor,           # scalar VQ + commitment loss
                  "encoding_indices": torch.Tensor   # discrete indices [B, 1, T]
                }
        """
        # u: [B, D, T]
        u_perm = u.permute(0, 2, 1).contiguous()     # [B, T, D]
        flat_u = u_perm.view(-1, self.embedding_dim) # [B*T, D]

        # Squared L2 distances to codebook
        distances = (
            flat_u.pow(2).sum(1, keepdim=True)
            - 2 * flat_u @ self.embedding.weight.t()
            + self.embedding.weight.pow(2).sum(1)
        )
        encoding_indices = torch.argmin(distances, dim=1)         # [B*T]
        quantized = self.embedding(encoding_indices).view(u_perm.shape)  # [B, T, D]
        quantized = quantized.permute(0, 2, 1).contiguous()       # [B, D, T]

        # VQ losses
        commitment_loss = F.mse_loss(quantized.detach(), u)
        codebook_loss = F.mse_loss(quantized, u.detach())
        vq_loss = codebook_loss + self.commitment_cost * commitment_loss

        # Straight-through
        z = u + (quantized - u).detach()

        # Reshape encoding indices to [B, 1, T]
        encoding_indices = encoding_indices.view(u.shape[0], 1, u.shape[2])

        return {
            "u": u,                               # encoder output
            "z": z,                               # quantized (straight-through)
            "vq_loss": vq_loss,                   # scalar
            "encoding_indices": encoding_indices  # [B, 1, T]
        }


class Decoder(nn.Module):
    """
    Description
        Transposed-convolutional decoder that upsamples quantized latents (plus
        speaker embedding) back to mel-spectrograms.

    Inputs (to __init__)
        latent_dim : int, default=128
            Latent channel dimensionality expected from VQ.
        speaker_emb_dim : int, default=64
            Speaker embedding size.
        num_speakers : int, default=50
            Number of speakers for the embedding table.
        out_channels : int, default=80
            Output mel bins.
        hidden_channels : int, default=256
            Internal channels for deconv stack.
        num_layers : int, default=4
            Number of ConvTranspose1d upsampling layers (stride=2).

    Outputs / Attributes
        speaker_embedding : nn.Embedding
            Speaker lookup table.
        deconv_stack : nn.Sequential
            Upsampling stack.
        to_mel : nn.Conv1d
            Final 1x1 mapping to mel bins.
    """
    def __init__(self, latent_dim=128, speaker_emb_dim=64, num_speakers=50,
                 out_channels=80, hidden_channels=256, num_layers=4):
        super().__init__()
        self.speaker_embedding = nn.Embedding(num_speakers, speaker_emb_dim)
        in_channels = latent_dim + speaker_emb_dim

        layers = []
        channels = in_channels
        for i in range(num_layers):
            layers.append(
                nn.ConvTranspose1d(
                    channels,
                    hidden_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    output_padding=0 if i < num_layers - 1 else 1  # final adjust
                )
            )
            layers.append(nn.ReLU())
            channels = hidden_channels

        self.deconv_stack = nn.Sequential(*layers)
        self.to_mel = nn.Conv1d(channels, out_channels, kernel_size=1)

    def forward(self, quantized, speaker_ids):
        """
        Description
            Decode quantized latents conditioned on speaker ID to a mel spectrogram.

        Inputs
            quantized : torch.Tensor
                Quantized latent sequence [B, latent_dim, T].
            speaker_ids : torch.Tensor
                Speaker indices [B].

        Outputs
            torch.Tensor
                Reconstructed mel spectrogram [B, mel_bins, T_recon].
        """
        # quantized: [B, latent_dim, T]
        # speaker_ids: [B]
        speaker_emb = self.speaker_embedding(speaker_ids)          # [B, speaker_emb_dim]
        B, _, T = quantized.shape
        speaker_expanded = speaker_emb.unsqueeze(-1).expand(B, speaker_emb.size(1), T)  # [B, D_s, T]
        x = torch.cat([quantized, speaker_expanded], dim=1)        # [B, latent_dim + D_s, T]
        x = self.deconv_stack(x)
        mel_out = self.to_mel(x)                                   # [B, mel_bins, T_recon]
        return mel_out


# -------- Positional Text Encoder --------

class PositionalEncoding(nn.Module):
    """
    Description
        Fixed sinusoidal positional encoding for token embeddings (Transformer-ready).

    Inputs (to __init__)
        d_model : int
            Model dimension for the added positional vectors.
        max_len : int, default=5000
            Maximum sequence length supported.

    Outputs / Attributes
        pe : torch.Buffer
            Cached positional encodings [1, max_len, d_model].
    """
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):  # x: [B, T, D]
        """
        Description
            Add positional encodings to token embeddings.

        Inputs
            x : torch.Tensor
                Token embeddings [B, T, D].

        Outputs
            torch.Tensor
                Position-enriched embeddings [B, T, D].
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class TransformerTextEncoder(nn.Module):
    """
    Description
        Mini Transformer encoder for text tokens, producing contextualized embeddings
        for conditioning the WaveNet prior.

    Inputs (to __init__)
        vocab_size : int
            Size of vocabulary for token embedding.
        model_dim : int
            Transformer model dimension.
        num_heads : int
            Number of attention heads.
        num_layers : int
            Number of TransformerEncoder layers.
        max_len : int, default=5000
            Max supported text length.
        dropout : float, default=0.1
            Dropout inside encoder layers.
        pad_idx : int, default=0
            Padding index for attention masks.

    Outputs / Attributes
        embedding : nn.Embedding
        positional_encoding : PositionalEncoding
        transformer_encoder : nn.TransformerEncoder
    """
    def __init__(self, vocab_size, model_dim, num_heads, num_layers, max_len=5000, dropout=0.1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, model_dim, padding_idx=pad_idx)
        self.positional_encoding = PositionalEncoding(d_model=model_dim, max_len=max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.pad_idx = pad_idx

    def forward(self, text_tokens):
        """
        Description
            Encode token IDs into contextualized sequence embeddings.

        Inputs
            text_tokens : torch.Tensor
                Padded token IDs [B, T].

        Outputs
            torch.Tensor
                Contextualized embeddings [B, T, D].
        """
        embedded = self.embedding(text_tokens)                      # [B, T, D]
        embedded = self.positional_encoding(embedded)               # [B, T, D]
        src_key_padding_mask = (text_tokens == self.pad_idx)        # [B, T]
        output = self.transformer_encoder(
            embedded,
            src_key_padding_mask=src_key_padding_mask
        )                                                           # [B, T, D]
        return output


# -------- WaveNet Prior --------

class CausalConv1d(nn.Conv1d):
    """
    Description
        1D convolution with causal padding to prevent information leakage from the future.

    Inputs (to __init__)
        in_channels : int
        out_channels : int
        kernel_size : int
        dilation : int, default=1

    Outputs
        Forward returns conv output with causal trimming: shape [B, C_out, T].
    """
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        self.__padding = (kernel_size - 1) * dilation
        super().__init__(in_channels, out_channels, kernel_size,
                         padding=self.__padding, dilation=dilation)

    def forward(self, x):
        """
        Description
            Apply causal convolution (trim right-side padding).

        Inputs
            x : torch.Tensor
                Input sequence [B, C_in, T].

        Outputs
            torch.Tensor
                Output sequence [B, C_out, T].
        """
        out = super().forward(x)
        if self.__padding != 0:
            return out[:, :, :-self.__padding]  # trim to keep causality
        return out


class WaveNetResidualBlock(nn.Module):
    """
    Description
        A single gated residual block used in the WaveNet prior, conditioned on
        text+speaker features.

    Inputs (to __init__)
        channels : int
            Residual/skip channel size.
        dilation : int
            Dilation factor for the causal conv.
        condition_dim : int
            Channel dimension of the conditioning features.

    Outputs / Attributes
        conv : CausalConv1d
        cond_proj : nn.Conv1d
        res_proj : nn.Conv1d
        skip_proj : nn.Conv1d
    """
    def __init__(self, channels, dilation, condition_dim):
        super().__init__()
        self.conv = CausalConv1d(channels, channels * 2, kernel_size=3, dilation=dilation)
        self.cond_proj = nn.Conv1d(condition_dim, channels * 2, kernel_size=1)
        self.res_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.skip_proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x, c):
        """
        Description
            Run gated activation with conditioning and produce residual + skip outputs.

        Inputs
            x : torch.Tensor
                Residual stream [B, C, T].
            c : torch.Tensor
                Conditioning features [B, C_cond, T].

        Outputs
            Tuple[torch.Tensor, torch.Tensor]
                (residual_out: [B, C, T], skip_out: [B, C, T])
        """
        y = self.conv(x) + self.cond_proj(c)
        gate, filter_ = y.chunk(2, dim=1)
        activated = torch.sigmoid(gate) * torch.tanh(filter_)
        res_out = self.res_proj(activated)
        skip_out = self.skip_proj(activated)
        return x + res_out, skip_out


class WaveNetPrior(nn.Module):
    """
    Description
        Autoregressive prior over VQ code indices, conditioned on text and speaker.
        Takes previous discrete codes as input and predicts the next code (logits).

    Inputs (to __init__)
        vocab_size : int
            Vocabulary size for text encoder embedding.
        num_speaker : int
            Number of speakers.
        num_embeddings : int
            Size of the VQ codebook (target class count).
        pad_idx : int
            Padding index used for text tokens.
        max_text_len : int, default=5000
        hidden_channels : int, default=128
            Residual/skip channel size in WaveNet.
        n_layers : int, default=20
            Number of residual blocks (dilated).
        speaker_dim : int, default=64
            Speaker embedding size.
        text_encoder_model_dim : int, default=256
        text_encoder_num_heads : int, default=4
        text_encoder_num_layers : int, default=3
        text_encoder_dropout : float, default=0.1
        vq_downsample_factor : int, default=8
            (Reserved) Upsampling factor for conditioning alignment.

    Outputs / Attributes
        text_encoder : TransformerTextEncoder
        speaker_embedding : nn.Embedding
        code_embedding : nn.Embedding
        blocks : nn.ModuleList
        output_layers : nn.Sequential
    """
    def __init__(self,
                 vocab_size,
                 num_speaker,
                 num_embeddings,
                 pad_idx,
                 max_text_len=5000,
                 hidden_channels=128,
                 n_layers=20,
                 speaker_dim=64,
                 text_encoder_model_dim=256,
                 text_encoder_num_heads=4,
                 text_encoder_num_layers=3,
                 text_encoder_dropout=0.1,
                 vq_downsample_factor=8):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.vq_downsample_factor = vq_downsample_factor

        # Conditioning
        self.text_encoder = TransformerTextEncoder(
            vocab_size=vocab_size,
            model_dim=text_encoder_model_dim,
            num_heads=text_encoder_num_heads,
            num_layers=text_encoder_num_layers,
            dropout=text_encoder_dropout,
            pad_idx=pad_idx,
            max_len=max_text_len
        )
        self.speaker_embedding = nn.Embedding(num_embeddings=num_speaker, embedding_dim=speaker_dim)
        condition_dim = text_encoder_model_dim + speaker_dim

        # (Optional) Upsampler for generality; currently identity
        self.condition_upsampler = nn.Sequential(
            nn.ConvTranspose1d(condition_dim, condition_dim, kernel_size=self.vq_downsample_factor,
                               stride=self.vq_downsample_factor),
            nn.ReLU()
        )

        # WaveNet Core
        self.code_embedding = nn.Embedding(num_embeddings, hidden_channels)
        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            dilation = 2 ** (i % 10)
            self.blocks.append(WaveNetResidualBlock(hidden_channels, dilation, condition_dim))

        self.output_layers = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, num_embeddings, kernel_size=1)
        )

    def forward(self, latent_indices, text_tokens, speaker_id):
        """
        Description
            Predict next-code logits given previous latent code indices and conditioning.

        Inputs
            latent_indices : torch.Tensor
                Previous discrete codes [B, T] (integer IDs).
            text_tokens : torch.Tensor
                Padded text token IDs [B, L].
            speaker_id : torch.Tensor
                Speaker indices [B].

        Outputs
            torch.Tensor
                Logits over codebook entries at each timestep [B, num_embeddings, T].
        """
        # text cond
        text_emb = self.text_encoder(text_tokens)                       # [B, L, D_text]
        speaker_emb = self.speaker_embedding(speaker_id)                # [B, D_spk]
        speaker_emb = speaker_emb.unsqueeze(1).expand(-1, text_emb.size(1), -1)  # [B, L, D_spk]
        c = torch.cat([text_emb, speaker_emb], dim=-1).permute(0, 2, 1)         # [B, D_cond, L]

        # (Often identity if lengths align)
        c_upsampled = c
        if c_upsampled.size(-1) > latent_indices.size(-1):
            c_upsampled = c_upsampled[..., :latent_indices.size(-1)]
        elif c_upsampled.size(-1) < latent_indices.size(-1):
            c_upsampled = F.pad(c_upsampled, (0, latent_indices.size(-1) - c_upsampled.size(-1)), "constant", 0)

        # Shifted input to satisfy causality
        x_shifted = F.pad(latent_indices, (1, -1), "constant", 0)       # [B, T]
        x_emb = self.code_embedding(x_shifted.long()).permute(0, 2, 1)  # [B, C, T]

        skip_connections = []
        out = x_emb
        for block in self.blocks:
            out, skip = block(out, c_upsampled)
            skip_connections.append(skip)

        total_skip = torch.sum(torch.stack(skip_connections), dim=0)
        logits = self.output_layers(total_skip)                         # [B, num_embeddings, T]
        return logits


# =========================
# HiFi-GAN Loader
# =========================

def load_hifigan_vocoder(config_path: str, ckpt_dir: str, device: torch.device):
    """
    Description
        Load a HiFi-GAN Generator using a config JSON and a checkpoint directory.

    Inputs
        config_path : str
            Path to HiFi-GAN config.json.
        ckpt_dir : str
            Directory containing a generator* checkpoint file.
        device : torch.device
            Target device.

    Outputs
        Tuple[Generator, AttrDict]
            (initialized generator in eval mode, parsed config as AttrDict)

    Raises
        FileNotFoundError
            If no generator* checkpoint is found in the directory.
    """
    with open(config_path, "r") as f:
        cfg = AttrDict(json.load(f))
    gen = Generator(cfg).to(device)
    # find a generator checkpoint
    ckpt = None
    for fn in os.listdir(ckpt_dir):
        if fn.startswith("generator"):
            ckpt = torch.load(os.path.join(ckpt_dir, fn), map_location=device)
            break
    if ckpt is None:
        raise FileNotFoundError(f"No generator* checkpoint found in {ckpt_dir}")
    state = ckpt.get("generator", ckpt)
    gen.load_state_dict(state, strict=True)
    gen.eval()
    return gen, cfg


# =========================
# NEW: VQ-VAE wrapper
# =========================

class TTS_VQVAE(nn.Module):
    """
    Description
        High-level wrapper around (Encoder -> VectorQuantizer -> Decoder) for TTS mel modeling.
        Provides convenient APIs for training (forward), reconstruction, code extraction,
        time/length mapping, and saving/loading configuration + weights.

    Inputs (to __init__)
        mel_dim : int, default=80
            Number of mel bins.
        hidden_channels : int, default=256
            Internal channels for encoder/decoder.
        latent_dim : int, default=128
            Latent channel size.
        num_layers : int, default=4
            Number of strided encoder layers and decoder upsampling layers.
        num_codebook : int, default=512
            Size of VQ codebook.
        commitment_cost : float, default=0.25
            Commitment loss weight for VQ.
        num_speakers : int, default=50
            Speaker count for conditioning.
        speaker_emb_dim : int, default=64
            Speaker embedding dimension.

    Outputs / Attributes
        encoder : Encoder
        vq : VectorQuantizer
        decoder : Decoder
        _cfg_vqvae : dict
            Cached configuration for export.
    """
    def __init__(
        self,
        mel_dim: int = 80,
        hidden_channels: int = 256,
        latent_dim: int = 128,
        num_layers: int = 4,
        num_codebook: int = 512,
        commitment_cost: float = 0.25,
        num_speakers: int = 50,
        speaker_emb_dim: int = 64,
    ):
        super().__init__()
        self.encoder = Encoder(mel_dim, hidden_channels, latent_dim, num_layers)
        self.vq = VectorQuantizer(num_embeddings=num_codebook, embedding_dim=latent_dim, commitment_cost=commitment_cost)
        self.decoder = Decoder(
            latent_dim=latent_dim,
            speaker_emb_dim=speaker_emb_dim,
            num_speakers=num_speakers,
            out_channels=mel_dim,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
        )

        # cache for config export
        self._cfg_vqvae = {
            "mel_dim": mel_dim,
            "hidden_channels": hidden_channels,
            "latent_dim": latent_dim,
            "num_layers": num_layers,
            "num_codebook": num_codebook,
            "commitment_cost": commitment_cost,
            "num_speakers": num_speakers,
            "speaker_emb_dim": speaker_emb_dim,
        }

    # --------- Convenience I/O ---------

    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Description
            Run the encoder on mel inputs.

        Inputs
            mel : torch.Tensor
                Mel spectrograms [B, mel_bins, T].

        Outputs
            torch.Tensor
                Latent features [B, latent_dim, T'].
        """
        return self.encoder(mel)

    def quantize(self, u: torch.Tensor) -> Dict[str, Any]:
        """
        Description
            Vector-quantize encoder features.

        Inputs
            u : torch.Tensor
                Encoder features [B, D, T].

        Outputs
            dict
                Same schema as VectorQuantizer.forward().
        """
        return self.vq(u)

    def decode(self, z_q: torch.Tensor, speaker_ids: torch.Tensor) -> torch.Tensor:
        """
        Description
            Decode quantized latents to mel, conditioned on speaker.

        Inputs
            z_q : torch.Tensor
                Quantized latents [B, D, T'].
            speaker_ids : torch.Tensor
                Speaker indices [B].

        Outputs
            torch.Tensor
                Reconstructed mel [B, mel_bins, T_recon].
        """
        return self.decoder(z_q, speaker_ids)

    # --------- Training forward ---------

    def forward(self, mel: torch.Tensor, speaker_ids: torch.Tensor) -> Dict[str, Any]:
        """
        Description
            Training pass computing reconstruction and VQ losses.

        Inputs
            mel : torch.Tensor
                Ground-truth mel spectrograms [B, mel_bins, T].
            speaker_ids : torch.Tensor
                Speaker indices [B].

        Outputs
            dict
                {
                  'mel_hat': [B, mel_bins, T_recon],
                  'recon_loss': scalar tensor,
                  'vq_loss': scalar tensor,
                  'total_loss': scalar tensor,
                  'encoding_indices': [B, 1, T']
                }
        """
        u = self.encode(mel)
        vq_out = self.quantize(u)
        z_q = vq_out["z"]
        mel_hat = self.decode(z_q, speaker_ids)

        # Align time dims if needed
        if mel_hat.size(-1) != mel.size(-1):
            T_pred = mel_hat.size(-1)
            T_true = mel.size(-1)
            if T_true >= T_pred:
                mel_aligned = mel[..., :T_pred]
            else:
                mel_aligned = F.pad(mel, (0, T_pred - T_true), "constant", 0.0)
        else:
            mel_aligned = mel

        recon_loss = F.mse_loss(mel_hat, mel_aligned)
        total_loss = recon_loss + vq_out["vq_loss"]

        return {
            "mel_hat": mel_hat,
            "recon_loss": recon_loss,
            "vq_loss": vq_out["vq_loss"],
            "total_loss": total_loss,
            "encoding_indices": vq_out["encoding_indices"],
        }

    # --------- Inference utilities ---------

    @torch.no_grad()
    def reconstruct(self, mel: torch.Tensor, speaker_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Description
            Reconstruct mel and return discrete code indices.

        Inputs
            mel : torch.Tensor
                Input mel [B, mel_bins, T].
            speaker_ids : torch.Tensor
                Speaker indices [B].

        Outputs
            Tuple[torch.Tensor, torch.Tensor]
                (mel_hat: [B, mel_bins, T_recon], encoding_indices: [B, 1, T'])
        """
        self.eval()
        u = self.encode(mel)
        vq_out = self.quantize(u)
        mel_hat = self.decode(vq_out["z"], speaker_ids)
        return mel_hat, vq_out["encoding_indices"]

    @torch.no_grad()
    def codes_to_mel(self, encoding_indices: torch.Tensor, speaker_ids: torch.Tensor) -> torch.Tensor:
        """
        Description
            Convert discrete code indices back to mel via the decoder.

        Inputs
            encoding_indices : torch.Tensor
                Code indices [B, 1, T'].
            speaker_ids : torch.Tensor
                Speaker indices [B].

        Outputs
            torch.Tensor
                Reconstructed mel [B, mel_bins, T_recon].
        """
        self.eval()
        # embedding look-up produces [B, T', D]
        z_q = self.vq.embedding(encoding_indices.squeeze(1))  # [B, T', D]
        z_q = z_q.permute(0, 2, 1).contiguous()               # [B, D, T']
        mel_hat = self.decode(z_q, speaker_ids)
        return mel_hat

    # --------- Stride/length helpers ---------

    def total_upsample_stride(self) -> int:
        """
        Description
            Compute total temporal upsampling factor of the decoder.

        Inputs
            (none)

        Outputs
            int
                Product of ConvTranspose1d strides.
        """
        stride = 1
        for m in self.decoder.modules():
            if isinstance(m, nn.ConvTranspose1d):
                stride *= (m.stride[0] if isinstance(m.stride, tuple) else m.stride)
        return stride

    def length_map(self, hop_size: int, sampling_rate: int) -> Dict[str, float]:
        """
        Description
            Compute mapping between code indices and real time.

        Inputs
            hop_size : int
                Mel hop size (samples).
            sampling_rate : int
                Audio sampling rate (Hz).

        Outputs
            dict
                {
                  "frames_per_index": float,
                  "seconds_per_index": float,
                  "decoder_stride": int,
                  "hop_size": int,
                  "sampling_rate": int
                }
        """
        total_stride = self.total_upsample_stride()  # frames per latent step before hop
        frames_per_index = total_stride / hop_size
        seconds_per_index = frames_per_index * (hop_size / sampling_rate)
        return {
            "frames_per_index": float(frames_per_index),
            "seconds_per_index": float(seconds_per_index),
            "decoder_stride": int(total_stride),
            "hop_size": int(hop_size),
            "sampling_rate": int(sampling_rate),
        }

    # --------- Save/Load ---------

    def export_config(self) -> Dict[str, Any]:
        """
        Description
            Export the VQ-VAE configuration dictionary.

        Inputs
            (none)

        Outputs
            dict
                {"vqvae": <config dict>}
        """
        return {
            "vqvae": self._cfg_vqvae
        }

    def save_all(self, out_dir: str,
                 wavenet_cfg: Optional[Dict[str, Any]] = None,
                 metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Description
            Save encoder/vq/decoder weights and merge config (optionally with WaveNet cfg/metadata).

        Inputs
            out_dir : str
                Output directory to write files.
            wavenet_cfg : Optional[dict], default=None
                If provided, saved under "wavenet" in config.json.
            metadata : Optional[dict], default=None
                Arbitrary info saved under "metadata".

        Outputs
            None
            (Writes encoder.pt, vq_layer.pt, decoder.pt, and config.json)
        """
        os.makedirs(out_dir, exist_ok=True)
        torch.save(self.encoder.state_dict(), os.path.join(out_dir, "encoder.pt"))
        torch.save(self.vq.state_dict(), os.path.join(out_dir, "vq_layer.pt"))
        torch.save(self.decoder.state_dict(), os.path.join(out_dir, "decoder.pt"))

        cfg = self.export_config()

        if wavenet_cfg is not None:
            cfg["wavenet"] = dict(wavenet_cfg)
        if metadata is not None:
            cfg["metadata"] = dict(metadata)

        # If an existing config exists, merge (favor new values)
        existing_path = os.path.join(out_dir, "config.json")
        if os.path.exists(existing_path):
            try:
                with open(existing_path, "r") as f:
                    existing = json.load(f)
                existing.update(cfg)
                cfg = existing
            except Exception:
                pass

        with open(existing_path, "w") as f:
            json.dump(cfg, f, indent=2)

    @staticmethod
    def load_from_dir(model_dir: str, device: torch.device) -> "TTS_VQVAE":
        """
        Description
            Recreate a TTS_VQVAE from saved weights and config.

        Inputs
            model_dir : str
                Directory containing config.json, encoder.pt, vq_layer.pt, decoder.pt.
            device : torch.device
                Target device.

        Outputs
            TTS_VQVAE
                Loaded model on the given device.
        """
        with open(os.path.join(model_dir, "config.json"), "r") as f:
            cfg = json.load(f)["vqvae"]
        model = TTS_VQVAE(
            mel_dim=cfg["mel_dim"],
            hidden_channels=cfg["hidden_channels"],
            latent_dim=cfg["latent_dim"],
            num_layers=cfg["num_layers"],
            num_codebook=cfg["num_codebook"],
            commitment_cost=cfg["commitment_cost"],
            num_speakers=cfg["num_speakers"],
            speaker_emb_dim=cfg.get("speaker_emb_dim", 64),
        ).to(device)
        model.encoder.load_state_dict(torch.load(os.path.join(model_dir, "encoder.pt"), map_location=device))
        model.vq.load_state_dict(torch.load(os.path.join(model_dir, "vq_layer.pt"), map_location=device))
        model.decoder.load_state_dict(torch.load(os.path.join(model_dir, "decoder.pt"), map_location=device))
        return model


# =========================
# OPTIONAL: Full system wrapper (VQ-VAE + WaveNetPrior + Vocoder)
# =========================

class TTSSystem(nn.Module):
    """
    Description
        End-to-end TTS wrapper bundling VQ-VAE, WaveNet prior, and an optional HiFi-GAN vocoder.
        Provides utilities to sample discrete codes, decode to mel, and (optionally) vocode.

    Inputs (to __init__)
        vqvae : TTS_VQVAE
            Trained/initialized VQ-VAE.
        wavenet_prior : WaveNetPrior
            Prior model mapping text+speaker -> code logits.
        num_embeddings : int
            VQ codebook size (for convenience/reference).
        pad_idx : int
            Padding index for text tokens.
        vocoder : Optional[nn.Module], default=None
            HiFi-GAN generator (or compatible) for waveform synthesis.
        vocoder_sr : Optional[int], default=None
            Sampling rate associated with the vocoder.
        device : Optional[torch.device], default=None
            Target device; auto-selects CUDA if available.

    Outputs / Attributes
        vqvae : TTS_VQVAE
        wavenet : WaveNetPrior
        vocoder : Optional[nn.Module]
        device : torch.device
    """
    def __init__(
        self,
        vqvae: TTS_VQVAE,
        wavenet_prior: WaveNetPrior,
        num_embeddings: int,
        pad_idx: int,
        vocoder: Optional[nn.Module] = None,
        vocoder_sr: Optional[int] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.vqvae = vqvae
        self.wavenet = wavenet_prior
        self.num_embeddings = num_embeddings
        self.pad_idx = pad_idx
        self.vocoder = vocoder
        self.vocoder_sr = vocoder_sr
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @torch.no_grad()
    def sample_prior(self, text_tokens: torch.Tensor, speaker_ids: torch.Tensor, seq_len: int, temperature: float = 1.0):
        """
        Description
            Autoregressively sample a sequence of discrete VQ codes from the WaveNet prior.

        Inputs
            text_tokens : torch.Tensor
                Padded token IDs [B, T_text].
            speaker_ids : torch.Tensor
                Speaker indices [B].
            seq_len : int
                Number of codes to sample.
            temperature : float, default=1.0
                Softmax temperature applied to logits.

        Outputs
            torch.Tensor
                Sampled code indices [B, seq_len].
        """
        self.eval()
        batch_size = text_tokens.size(0)
        samples = torch.zeros((batch_size, 1), dtype=torch.long, device=text_tokens.device)
        for _ in range(1, seq_len):
            logits = self.wavenet(samples, text_tokens, speaker_ids)  # [B, num_embeddings, T]
            logits_t = logits[:, :, -1] / temperature
            probs = F.softmax(logits_t, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)      # [B, 1]
            samples = torch.cat([samples, next_token], dim=1)
        return samples  # [B, seq_len]

    @torch.no_grad()
    def tokens_to_mel(self, latent_indices: torch.Tensor, speaker_ids: torch.Tensor) -> torch.Tensor:
        """
        Description
            Decode a sequence of VQ code indices into a mel spectrogram.

        Inputs
            latent_indices : torch.Tensor
                Discrete codes [B, T'].
            speaker_ids : torch.Tensor
                Speaker indices [B].

        Outputs
            torch.Tensor
                Mel spectrogram [B, 80, T_recon].
        """
        return self.vqvae.codes_to_mel(latent_indices.unsqueeze(1), speaker_ids)

    @torch.no_grad()
    def mel_to_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Description
            Convert mel spectrogram(s) to waveform(s) using the attached vocoder.

        Inputs
            mel : torch.Tensor
                Mel spectrogram(s) [B, 80, T].

        Outputs
            torch.Tensor
                Waveform tensor [B, wav_len].

        Raises
            RuntimeError
                If no vocoder is attached.
        """
        if self.vocoder is None:
            raise RuntimeError("No vocoder attached in TTSSystem.")
        self.vocoder.eval()
        audio = self.vocoder(mel.to(self.device))  # [B, wav_len]
        return audio

    # -------- Save / Load combined --------

    def save_all(self, out_dir: str,
                 wavenet_cfg: Dict[str, Any],
                 metadata: Dict[str, Any],
                 vocab: Optional[Dict[str, int]] = None) -> None:
        """
        Description
            Save VQ-VAE parts, WaveNet prior weights, and a merged config.json (+ optional vocab).

        Inputs
            out_dir : str
                Target directory to write files.
            wavenet_cfg : Dict[str, Any]
                Hyperparameters needed to rebuild the WaveNet prior.
            metadata : Dict[str, Any]
                Arbitrary metadata (e.g., speaker2idx, hop_size, sampling_rate, length_map).
            vocab : Optional[Dict[str, int]], default=None
                If provided, also writes vocab.json.

        Outputs
            None
            (Writes encoder.pt, vq_layer.pt, decoder.pt, wavenet_prior.pt, config.json, and optionally vocab.json)
        """
        os.makedirs(out_dir, exist_ok=True)

        # 1) Save weights
        torch.save(self.vqvae.encoder.state_dict(), os.path.join(out_dir, "encoder.pt"))
        torch.save(self.vqvae.vq.state_dict(),      os.path.join(out_dir, "vq_layer.pt"))
        torch.save(self.vqvae.decoder.state_dict(), os.path.join(out_dir, "decoder.pt"))
        torch.save(self.wavenet.state_dict(),       os.path.join(out_dir, "wavenet_prior.pt"))

        # 2) Compute/merge length map if possible
        meta = dict(metadata) if metadata is not None else {}
        if "length_map" not in meta:
            hop = meta.get("hop_size")
            sr = meta.get("sampling_rate")
            if hop is not None and sr is not None:
                meta["length_map"] = self.vqvae.length_map(hop, sr)

        # 3) Build full config
        cfg = self.vqvae.export_config()
        cfg["wavenet"] = dict(wavenet_cfg)
        cfg["metadata"] = meta

        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

        # 4) Write vocab if provided
        if vocab is not None:
            with open(os.path.join(out_dir, "vocab.json"), "w") as f:
                json.dump(vocab, f, indent=2)

    @staticmethod
    def load_from_dir(model_dir: str, vocab_size: int, device: torch.device) -> Tuple["TTSSystem", Dict[str, Any]]:
        """
        Description
            Reconstruct a TTSSystem from files written by save_all().

        Inputs
            model_dir : str
                Directory containing config.json and saved weights.
            vocab_size : int
                Vocabulary size for rebuilding the WaveNet text encoder.
            device : torch.device
                Target device.

        Outputs
            Tuple[TTSSystem, Dict[str, Any]]
                (loaded system on device, full merged config dictionary)
        """
        with open(os.path.join(model_dir, "config.json"), "r") as f:
            full_cfg = json.load(f)
        vqcfg = full_cfg["vqvae"]
        wncfg = full_cfg["wavenet"]

        # VQ-VAE
        vqvae = TTS_VQVAE(
            mel_dim=vqcfg["mel_dim"],
            hidden_channels=vqcfg["hidden_channels"],
            latent_dim=vqcfg["latent_dim"],
            num_layers=vqcfg["num_layers"],
            num_codebook=vqcfg["num_codebook"],
            commitment_cost=vqcfg["commitment_cost"],
            num_speakers=vqcfg["num_speakers"],
            speaker_emb_dim=vqcfg.get("speaker_emb_dim", 64),
        ).to(device)
        vqvae.encoder.load_state_dict(torch.load(os.path.join(model_dir, "encoder.pt"), map_location=device))
        vqvae.vq.load_state_dict(torch.load(os.path.join(model_dir, "vq_layer.pt"), map_location=device))
        vqvae.decoder.load_state_dict(torch.load(os.path.join(model_dir, "decoder.pt"), map_location=device))

        # WaveNet
        wavenet = WaveNetPrior(
            vocab_size=vocab_size,
            num_speaker=wncfg["num_speakers"],
            num_embeddings=wncfg["num_embeddings"],
            hidden_channels=wncfg["hidden_channels"],
            n_layers=wncfg["n_layers"],
            speaker_dim=wncfg["speaker_dim"],
            text_encoder_model_dim=wncfg["text_encoder_model_dim"],
            text_encoder_num_heads=wncfg["text_encoder_num_heads"],
            text_encoder_num_layers=wncfg["text_encoder_num_layers"],
            text_encoder_dropout=wncfg["text_encoder_dropout"],
            pad_idx=wncfg["pad_idx"],
            max_text_len=wncfg["max_text_len"],
        ).to(device)
        wavenet.load_state_dict(torch.load(os.path.join(model_dir, "wavenet_prior.pt"), map_location=device))

        system = TTSSystem(
            vqvae=vqvae,
            wavenet_prior=wavenet,
            num_embeddings=wncfg["num_embeddings"],
            pad_idx=wncfg["pad_idx"],
            vocoder=None,
            device=device,
        )
        return system, full_cfg
