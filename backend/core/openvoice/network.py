"""OpenVoice V2 tone-colour converter: zero-shot voice conversion in one forward pass.

A reference encoder summarizes a voice as a single 256-dim embedding. The flow removes the
source voice from the latent speech and puts the target voice in. No training is involved.

Reimplemented from https://github.com/myshell-ai/OpenVoice (MIT). Layer names match the
official checkpoint.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from core.openvoice.layers import LRELU_SLOPE, ResBlock, WaveNet

SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 256

SPEC_CHANNELS = N_FFT // 2 + 1
LATENT = 192
VOICE_DIM = 256


def spectrogram(wave: torch.Tensor) -> torch.Tensor:
    """Magnitude spectrogram: [B, samples] -> [B, 513, samples / 256]."""
    pad = (N_FFT - HOP_LENGTH) // 2
    wave = F.pad(wave.unsqueeze(1), (pad, pad), "reflect").squeeze(1)
    window = torch.hann_window(N_FFT, device=wave.device)
    spec = torch.stft(wave, N_FFT, HOP_LENGTH, window=window, center=False, return_complex=True)
    return torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-6)


class ReferenceEncoder(nn.Module):
    """Summarizes a recording of any length as one voice embedding."""

    def __init__(self):
        super().__init__()
        self.layernorm = nn.LayerNorm(SPEC_CHANNELS)
        channels = (1, 32, 32, 64, 64, 128, 128)
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1))
            for c_in, c_out in zip(channels, channels[1:])
        )
        n_bins = SPEC_CHANNELS
        for _ in self.convs:
            n_bins = (n_bins + 1) // 2
        self.gru = nn.GRU(channels[-1] * n_bins, 128, batch_first=True)
        self.proj = nn.Linear(128, VOICE_DIM)

    def forward(self, spec):
        x = self.layernorm(spec.transpose(1, 2)).unsqueeze(1)
        for conv in self.convs:
            x = F.relu(conv(x))
        _, state = self.gru(x.transpose(1, 2).flatten(2))
        return self.proj(state[0]).unsqueeze(-1)


class SpeechEncoder(nn.Module):
    """Encodes a spectrogram into latent speech frames."""

    def __init__(self):
        super().__init__()
        self.pre = nn.Conv1d(SPEC_CHANNELS, LATENT, 1)
        self.enc = WaveNet(LATENT, kernel_size=5, n_layers=16, gin_channels=VOICE_DIM)
        self.proj = nn.Conv1d(LATENT, LATENT * 2, 1)

    def forward(self, spec, g, noise_scale):
        mean, log_std = self.proj(self.enc(self.pre(spec), g)).chunk(2, dim=1)
        return mean + torch.randn_like(mean) * noise_scale * torch.exp(log_std)


class CouplingLayer(nn.Module):
    """Invertible layer that shifts one half of the channels based on the other."""

    def __init__(self):
        super().__init__()
        self.pre = nn.Conv1d(LATENT // 2, LATENT, 1)
        self.enc = WaveNet(LATENT, kernel_size=5, n_layers=4, gin_channels=VOICE_DIM)
        self.post = nn.Conv1d(LATENT, LATENT // 2, 1)

    def forward(self, x, g, reverse):
        x0, x1 = x.chunk(2, dim=1)
        shift = self.post(self.enc(self.pre(x0), g))
        return torch.cat([x0, x1 - shift if reverse else x1 + shift], dim=1)


class Flip(nn.Module):
    """Swaps the channel halves so the next coupling layer changes the other one."""

    def forward(self, x, g, reverse):
        return x.flip(1)


class Flow(nn.Module):
    """Maps speech to a voice-independent space, and back when reversed."""

    def __init__(self, n_flows: int = 4):
        super().__init__()
        self.flows = nn.ModuleList(
            layer for _ in range(n_flows) for layer in (CouplingLayer(), Flip())
        )

    def forward(self, x, g, reverse=False):
        for layer in reversed(self.flows) if reverse else self.flows:
            x = layer(x, g, reverse)
        return x


class Decoder(nn.Module):
    """HiFi-GAN vocoder: latent speech frames to a waveform."""

    UPSAMPLING = ((8, 16), (8, 16), (2, 4), (2, 4))  # (rate, kernel), multiplies to the hop
    KERNELS = (3, 7, 11)

    def __init__(self):
        super().__init__()
        channels = 512
        self.conv_pre = nn.Conv1d(LATENT, channels, 7, padding=3)
        self.cond = nn.Conv1d(VOICE_DIM, channels, 1)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        for rate, kernel in self.UPSAMPLING:
            self.ups.append(weight_norm(nn.ConvTranspose1d(
                channels, channels // 2, kernel, rate, padding=(kernel - rate) // 2
            )))
            channels //= 2
            self.resblocks.extend(ResBlock(channels, k, (1, 3, 5)) for k in self.KERNELS)
        self.conv_post = nn.Conv1d(channels, 1, 7, padding=3, bias=False)

    def forward(self, z, g):
        x = self.conv_pre(z) + self.cond(g)
        n = len(self.KERNELS)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, LRELU_SLOPE))
            x = sum(block(x) for block in self.resblocks[i * n:(i + 1) * n]) / n
        return torch.tanh(self.conv_post(F.leaky_relu(x)))


class ToneConverter(nn.Module):
    def __init__(self):
        super().__init__()
        self.ref_enc = ReferenceEncoder()
        self.enc_q = SpeechEncoder()
        self.flow = Flow()
        self.dec = Decoder()

    def embed(self, wave: torch.Tensor) -> torch.Tensor:
        """Voice embedding [B, 256, 1] of a recording [B, samples]."""
        return self.ref_enc(spectrogram(wave))

    def convert(self, wave, source_voice, target_voice, noise_scale: float = 0.3):
        """Replace the source voice with the target voice: [B, samples] -> [B, samples]."""
        # V2 conditions only the flow on the voice; the encoder and decoder get zeros.
        neutral = torch.zeros_like(source_voice)
        z = self.enc_q(spectrogram(wave), neutral, noise_scale)
        z = self.flow(z, source_voice)
        z = self.flow(z, target_voice, reverse=True)
        return self.dec(z, neutral)[:, 0]
