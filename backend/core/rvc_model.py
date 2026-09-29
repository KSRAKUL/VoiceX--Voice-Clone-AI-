"""
Voice X AI — RVC v2 Model Architecture

Defines the core neural network architecture for voice conversion:

- SynthesizerTrnMs768NSFsid: The RVC v2 generator model
  - Based on VITS (Variational Inference with adversarial learning for TTS)
  - Adapted for voice conversion: text encoder replaced with HuBERT feature encoder
  - NSF (Neural Source Filter) based synthesis with pitch (F0) conditioning
  - 768-dim input features from HuBERT v2

- MultiPeriodDiscriminator: Multi-period discriminator for adversarial training
  - Evaluates audio quality at multiple periodicities
  - Provides adversarial signal to train the generator

Adapted from the official RVC-Project with clean, documented code.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm, remove_weight_norm, spectral_norm
from typing import Optional, List


# ============================================================
# Utility layers
# ============================================================

def init_weights(m, mean=0.0, std=0.01):
    """Initialize weights of Conv1d layers."""
    if isinstance(m, nn.Conv1d):
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size, dilation=1):
    """Calculate padding for 'same' convolution."""
    return int((kernel_size * dilation - dilation) / 2)


# ============================================================
# Posterior Encoder
# ============================================================

class PosteriorEncoder(nn.Module):
    """
    Encodes audio features into a latent Gaussian distribution.
    Used during training to provide the posterior distribution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        kernel_size: int = 5,
        dilation_rate: int = 1,
        n_layers: int = 16,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = WaveNet(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, g=None):
        x_mask = torch.unsqueeze(
            self._sequence_mask(x_lengths, x.size(2)), 1
        ).to(x.dtype)
        x = self.pre(x) * x_mask
        x = self.enc(x, x_mask, g=g)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask

    @staticmethod
    def _sequence_mask(length, max_length=None):
        if max_length is None:
            max_length = length.max()
        x = torch.arange(max_length, dtype=length.dtype, device=length.device)
        return x.unsqueeze(0) < length.unsqueeze(1)


# ============================================================
# WaveNet layers
# ============================================================

class WaveNet(nn.Module):
    """WaveNet-style dilated convolution stack with optional speaker conditioning."""

    def __init__(
        self,
        hidden_channels: int,
        kernel_size: int = 5,
        dilation_rate: int = 1,
        n_layers: int = 16,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.hidden_channels = hidden_channels

        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()

        # Speaker conditioning layer (matches checkpoint cond_layer)
        if gin_channels != 0:
            self.cond_layer = weight_norm(
                nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1)
            )

        for i in range(n_layers):
            dilation = dilation_rate ** i
            padding = get_padding(kernel_size, dilation)
            self.in_layers.append(
                weight_norm(
                    nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation, padding=padding)
                )
            )
            if i < n_layers - 1:
                res_skip_channels = 2 * hidden_channels
            else:
                res_skip_channels = hidden_channels
            self.res_skip_layers.append(
                weight_norm(nn.Conv1d(hidden_channels, res_skip_channels, 1))
            )

    def forward(self, x, x_mask, g=None):
        output = torch.zeros_like(x)
        if g is not None:
            g = self.cond_layer(g)
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None:
                cond_offset = i * 2 * self.hidden_channels
                x_in = x_in + g[:, cond_offset:cond_offset + 2 * self.hidden_channels, :]
            acts = torch.sigmoid(x_in[:, :self.hidden_channels]) * torch.tanh(x_in[:, self.hidden_channels:])
            res_skip_acts = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                res_acts = res_skip_acts[:, :self.hidden_channels]
                x = (x + res_acts) * x_mask
                output = output + res_skip_acts[:, self.hidden_channels:]
            else:
                output = output + res_skip_acts
        return output * x_mask


# ============================================================
# Flow layers
# ============================================================

class Flip(nn.Module):
    """Channel-flip layer for normalizing flow (no learnable parameters)."""

    def forward(self, x, *args, reverse=False, **kwargs):
        x = torch.flip(x, [1])
        return x


class ResidualCouplingLayer(nn.Module):
    """Affine coupling layer with residual connection for normalizing flow."""

    def __init__(self, channels: int, hidden_channels: int, kernel_size: int, dilation_rate: int, n_layers: int, gin_channels: int = 0, mean_only: bool = False):
        super().__init__()
        self.half_channels = channels // 2
        self.mean_only = mean_only

        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WaveNet(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.post = nn.Conv1d(hidden_channels, self.half_channels * (1 if mean_only else 2), 1)
        self.post.weight.data.zero_()
        self.post.bias.data.zero_()

    def forward(self, x, x_mask, g=None, reverse=False):
        x0, x1 = torch.split(x, [self.half_channels] * 2, 1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        stats = self.post(h) * x_mask
        if not self.mean_only:
            m, logs = torch.split(stats, [self.half_channels] * 2, 1)
        else:
            m = stats
            logs = torch.zeros_like(m)
        if not reverse:
            x1 = m + x1 * torch.exp(logs) * x_mask
        else:
            x1 = (x1 - m) * torch.exp(-logs) * x_mask
        x = torch.cat([x0, x1], 1)
        return x


class ResidualCouplingBlock(nn.Module):
    """
    Stack of residual coupling layers interleaved with Flip layers.
    
    In the checkpoint, the flows ModuleList contains:
    - Index 0, 2, 4, 6: ResidualCouplingLayer (with parameters)
    - Index 1, 3, 5: Flip (no parameters)
    This matches the official RVC v2 architecture.
    """

    def __init__(self, channels: int, hidden_channels: int, kernel_size: int, dilation_rate: int, n_layers: int, n_flows: int = 4, gin_channels: int = 0, mean_only: bool = False):
        super().__init__()
        self.flows = nn.ModuleList()
        for i in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels, mean_only=mean_only)
            )
            if i < n_flows - 1:
                self.flows.append(Flip())

    def forward(self, x, x_mask, g=None, reverse=False):
        if not reverse:
            for flow in self.flows:
                x = flow(x, x_mask, g=g, reverse=False)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g=g, reverse=True)
        return x


# ============================================================
# Generator (HiFi-GAN decoder)
# ============================================================

LRELU_SLOPE = 0.1


class ResBlock1(nn.Module):
    """Residual block with dilated convolutions."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=get_padding(kernel_size, d)))
            for d in dilation
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=get_padding(kernel_size, 1)))
            for _ in dilation
        ])
        self.convs1.apply(init_weights)
        self.convs2.apply(init_weights)

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x


class Generator(nn.Module):
    """HiFi-GAN style generator that converts features to waveform."""

    def __init__(
        self,
        initial_channel: int,
        resblock_kernel_sizes: list,
        resblock_dilation_sizes: list,
        upsample_rates: list,
        upsample_initial_channel: int,
        upsample_kernel_sizes: list,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        self.conv_pre = weight_norm(nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3))

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        upsample_initial_channel // (2**i),
                        upsample_initial_channel // (2**(i + 1)),
                        k, u, padding=(k - u) // 2,
                    )
                )
            )

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2**(i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock1(ch, k, d))

        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

    def forward(self, x):
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = 0
            for j in range(self.num_kernels):
                xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x


# ============================================================
# NSF (Neural Source Filter) Generator
# ============================================================

class SourceModuleHnNSF(nn.Module):
    """
    Source module for NSF: generates harmonic source signal from F0.
    
    This is what allows pitch-conditioned synthesis — the source signal
    carries the fundamental frequency information.
    """

    def __init__(self, sampling_rate: int, harmonic_num: int = 0, sine_amp: float = 0.1, add_noise_std: float = 0.003, voiced_threshold: float = 0):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        self.sampling_rate = sampling_rate
        self.harmonic_num = harmonic_num
        self.voiced_threshold = voiced_threshold
        self.l_sin_gen = SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshold)
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, x, uv=None):
        sine_wavs, uv_out, _ = self.l_sin_gen(x, uv)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        return sine_merge, None, None


class SineGen(nn.Module):
    """Sine wave generator for harmonic source signal."""

    def __init__(self, samp_rate: int, harmonic_num: int = 0, sine_amp: float = 0.1, noise_std: float = 0.003, voiced_threshold: float = 0):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def _f02uv(self, f0):
        """Convert F0 to voiced/unvoiced decision."""
        uv = torch.ones_like(f0)
        uv = uv * (f0 > self.voiced_threshold)
        return uv

    def forward(self, f0, upp=None):
        with torch.no_grad():
            # Standardize input shape to [B, 1, T]
            if f0.ndim == 3:
                f0 = f0.transpose(1, 2)  # [B, T, 1] -> [B, 1, T]
            elif f0.ndim == 2:
                f0 = f0.unsqueeze(1)    # [B, T] -> [B, 1, T]

            # Generate harmonics
            f0_buf = torch.zeros(
                f0.shape[0], f0.shape[1], self.harmonic_num + 1, f0.shape[2],
                device=f0.device, dtype=f0.dtype
            )
            for idx in range(self.harmonic_num + 1):
                f0_buf[:, :, idx, :] = f0 * (idx + 1)

            # Phase accumulation
            rad = f0_buf / self.sampling_rate
            
            # Initial phase noise
            rand_ini = torch.rand(f0_buf.shape[0], self.harmonic_num + 1, device=f0.device, dtype=f0.dtype)
            rand_ini[:, 0] = 0  # No initial phase noise for fundamental frequency
            
            rad_values = rad.cumsum(dim=3) % 1.0
            rad_values[:, :, :, :1] = rad_values[:, :, :, :1] + rand_ini.unsqueeze(1).unsqueeze(-1)

            # Generate sine wave
            sines = torch.sin(2 * math.pi * rad_values)

            # Squeeze channel dim and transpose to [B, T, H] for Linear layer
            sines = sines.squeeze(1).transpose(1, 2)

            # Apply voiced/unvoiced mask
            uv = self._f02uv(f0).squeeze(1)

        return sines, uv, None


class GeneratorNSF(nn.Module):
    """
    HiFi-GAN generator with Neural Source Filter for pitch-conditioned synthesis.
    
    This is the core decoder that converts features + pitch → waveform.
    The NSF component generates a harmonic source signal from the F0 contour,
    which is injected into the upsampling layers to preserve pitch information.
    """

    def __init__(
        self,
        initial_channel: int,
        resblock_kernel_sizes: list,
        resblock_dilation_sizes: list,
        upsample_rates: list,
        upsample_initial_channel: int,
        upsample_kernel_sizes: list,
        gin_channels: int,
        sr: int,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        self.f0_upsamp = nn.Upsample(scale_factor=math.prod(upsample_rates))
        self.m_source = SourceModuleHnNSF(sampling_rate=sr)
        self.noise_convs = nn.ModuleList()

        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            c_cur = upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(
                weight_norm(nn.ConvTranspose1d(upsample_initial_channel // (2**i), c_cur, k, u, padding=(k - u) // 2))
            )
            if i + 1 < len(upsample_rates):
                stride_f0 = math.prod(upsample_rates[i + 1:])
                self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2))
            else:
                self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=1))

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2**(i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(ResBlock1(ch, k, d))

        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

        self.upp = math.prod(upsample_rates)

    def forward(self, x, f0, g=None):
        # Upsample F0 to match audio sample rate
        f0 = self.f0_upsamp(f0[:, None]).transpose(1, 2)
        har_source, _, _ = self.m_source(f0, self.upp)
        har_source = har_source.transpose(1, 2)

        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)

        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            x_source = self.noise_convs[i](har_source)
            x = x + x_source
            xs = 0
            for j in range(self.num_kernels):
                xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x


# ============================================================
# Main RVC v2 Synthesizer
# ============================================================

class SynthesizerTrnMs768NSFsid(nn.Module):
    """
    RVC v2 Voice Conversion Synthesizer.
    
    End-to-end architecture:
    1. HuBERT features (768-dim) → text encoder
    2. F0 pitch conditioning → NSF source signal
    3. FAISS-retrieved features blended in
    4. Posterior encoder (training) / flow (inference)
    5. NSF Generator → waveform output
    
    This is a VITS-based model adapted for voice conversion where the text
    encoder is replaced with a HuBERT feature encoder.
    """

    def __init__(
        self,
        spec_channels: int = 1025,
        segment_size: int = 32,
        inter_channels: int = 192,
        hidden_channels: int = 192,
        filter_channels: int = 768,
        n_heads: int = 2,
        n_layers: int = 6,
        kernel_size: int = 3,
        p_dropout: float = 0.0,
        resblock_kernel_sizes: list = None,
        resblock_dilation_sizes: list = None,
        upsample_rates: list = None,
        upsample_initial_channel: int = 512,
        upsample_kernel_sizes: list = None,
        spk_embed_dim: int = 109,
        gin_channels: int = 256,
        sr: int = 40000,
        **kwargs,
    ):
        super().__init__()
        self.spec_channels = spec_channels
        self.inter_channels = inter_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.segment_size = segment_size
        self.gin_channels = gin_channels
        self.spk_embed_dim = spk_embed_dim
        self.sr = sr

        # Default HiFi-GAN config for 40kHz
        if resblock_kernel_sizes is None:
            resblock_kernel_sizes = [3, 7, 11]
        if resblock_dilation_sizes is None:
            resblock_dilation_sizes = [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
        if upsample_rates is None:
            upsample_rates = [10, 10, 2, 2]
        if upsample_kernel_sizes is None:
            upsample_kernel_sizes = [16, 16, 4, 4]

        # Encoder: HuBERT features → hidden representation
        self.enc_p = TextEncoder768(
            inter_channels, hidden_channels, filter_channels,
            n_heads, n_layers, kernel_size, p_dropout,
        )

        # Decoder: NSF generator
        self.dec = GeneratorNSF(
            inter_channels, resblock_kernel_sizes, resblock_dilation_sizes,
            upsample_rates, upsample_initial_channel, upsample_kernel_sizes,
            gin_channels, sr,
        )

        # Posterior encoder (used during training, with speaker conditioning)
        self.enc_q = PosteriorEncoder(
            spec_channels, inter_channels, hidden_channels,
            5, 1, 16, gin_channels=gin_channels,
        )

        # Normalizing flow (mean_only=True, with speaker conditioning)
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels, mean_only=True,
        )

        # Speaker embedding
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def forward(self, phone, phone_lengths, pitch, pitchf, y, y_lengths, ds):
        """
        Training forward pass.
        
        Args:
            phone: HuBERT features [B, T, 768]
            phone_lengths: Length of each sequence
            pitch: Coarse pitch (quantized) [B, T]
            pitchf: Continuous F0 values [B, T]
            y: Target spectrogram [B, C, T]
            y_lengths: Spectrogram lengths
            ds: Speaker ID
        """
        g = self.emb_g(ds).unsqueeze(-1)  # [B, gin_channels, 1]

        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)

        z_p = self.flow(z, y_mask, g=g)

        # Random segment for training
        z_slice, ids_slice = self._rand_slice_segments(z, y_lengths, self.segment_size)
        pitchf_slice = self._slice_segments(pitchf, ids_slice, self.segment_size)

        o = self.dec(z_slice, pitchf_slice, g=g)

        return o, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)

    def infer(self, phone, phone_lengths, pitch, pitchf, ds, noise_scale=0.667):
        """
        Inference forward pass — converts source features to target voice.
        
        Args:
            phone: HuBERT features [1, T, 768] (possibly blended with FAISS retrieval)
            phone_lengths: Length tensor
            pitch: Coarse pitch [1, T]
            pitchf: Continuous F0 [1, T]
            ds: Speaker ID
            noise_scale: Amount of stochastic noise (lower = more deterministic)
            
        Returns:
            Converted audio waveform [1, 1, samples]
        """
        g = self.emb_g(ds).unsqueeze(-1)

        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)

        z_p = (m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)

        o = self.dec(z * x_mask, pitchf, g=g)

        return o, x_mask, (z, z_p, m_p, logs_p)

    @staticmethod
    def _rand_slice_segments(x, x_lengths, segment_size):
        b, d, t = x.size()
        ids_str_max = torch.clamp(x_lengths - segment_size - 1, min=0)
        ids_str = (torch.rand([b], device=x.device) * ids_str_max).to(dtype=torch.long)
        ret = torch.zeros(b, d, segment_size, device=x.device, dtype=x.dtype)
        for i in range(b):
            idx_str = ids_str[i]
            idx_end = idx_str + segment_size
            ret[i] = x[i, :, idx_str:idx_end]
        return ret, ids_str

    @staticmethod
    def _slice_segments(x, ids_str, segment_size):
        ret = torch.zeros(x.shape[0], segment_size, device=x.device, dtype=x.dtype)
        for i in range(x.shape[0]):
            idx_str = ids_str[i]
            idx_end = idx_str + segment_size
            s = x[i, idx_str:idx_end]
            ret[i, :len(s)] = s
        return ret


# ============================================================
# Text Encoder (actually HuBERT feature encoder)
# ============================================================

class TextEncoder768(nn.Module):
    """
    Encodes 768-dim HuBERT features + pitch into the model's latent space.
    
    Despite the name "TextEncoder" (inherited from VITS), this processes
    HuBERT features, not text. In RVC, the text encoder is repurposed as
    a content feature encoder.
    
    Architecture matches official RVC v2 pretrained weights exactly:
    - emb_phone: Linear(768, hidden_channels) for HuBERT feature projection
    - emb_pitch: Embedding(256, hidden_channels) for coarse pitch
    - encoder: Encoder768 with relative-position self-attention
    - proj: Conv1d for mean/variance output
    """

    def __init__(self, out_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout):
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels

        self.emb_phone = nn.Linear(768, hidden_channels)      # HuBERT 768-dim → hidden
        self.emb_pitch = nn.Embedding(256, hidden_channels)    # Coarse pitch embedding
        self.encoder = Encoder768(hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, phone, pitch, lengths):
        # phone: [B, T, 768] → project to [B, T, hidden] → transpose to [B, hidden, T]
        x = self.emb_phone(phone).transpose(1, 2) + self.emb_pitch(pitch).transpose(1, 2)
        x_mask = torch.unsqueeze(
            PosteriorEncoder._sequence_mask(lengths, x.size(2)), 1
        ).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return m, logs, x_mask


class LayerNormRVC(nn.Module):
    """Custom LayerNorm that uses gamma/beta parameter names (matching RVC checkpoint)."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        # x: [B, C, T]
        x = x.transpose(1, -1)  # [B, T, C]
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)  # [B, C, T]


class MultiHeadAttentionRVC(nn.Module):
    """
    Multi-head attention with relative position encoding.
    
    Uses Conv1d(1x1) for Q/K/V/O projections and learned relative position
    embeddings (emb_rel_k, emb_rel_v). Matches official RVC checkpoint keys:
    conv_q, conv_k, conv_v, conv_o, emb_rel_k, emb_rel_v.
    """

    def __init__(self, channels, out_channels, n_heads, p_dropout=0.0, window_size=10):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads
        self.window_size = window_size

        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)

        # Relative position embeddings
        rel_stddev = self.k_channels ** -0.5
        self.emb_rel_k = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)
        self.emb_rel_v = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)

    def forward(self, x, c, attn_mask=None):
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)

        x, _ = self.attention(q, k, v, mask=attn_mask)
        x = self.conv_o(x)
        return x

    def attention(self, query, key, value, mask=None):
        b, d, t_s, t_t = (*key.size(), query.size(2))
        query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        scores = torch.matmul(query / math.sqrt(self.k_channels), key.transpose(-2, -1))

        # Add relative position bias
        if self.window_size is not None:
            key_relative_embeddings = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = self._matmul_with_relative_keys(query / math.sqrt(self.k_channels), key_relative_embeddings)
            scores_local = self._relative_position_to_absolute_position(rel_logits)
            scores = scores + scores_local

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)

        p_attn = F.softmax(scores, dim=-1)
        p_attn = self.drop(p_attn)
        output = torch.matmul(p_attn, value)

        # Add relative position bias to values
        if self.window_size is not None:
            relative_weights = self._absolute_position_to_relative_position(p_attn)
            value_relative_embeddings = self._get_relative_embeddings(self.emb_rel_v, t_s)
            output = output + self._matmul_with_relative_values(relative_weights, value_relative_embeddings)

        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return output, p_attn

    def _matmul_with_relative_values(self, x, y):
        return torch.matmul(x, y.unsqueeze(0))

    def _matmul_with_relative_keys(self, x, y):
        return torch.matmul(x, y.unsqueeze(0).transpose(-2, -1))

    def _get_relative_embeddings(self, relative_embeddings, length):
        pad_length = max(length - (self.window_size + 1), 0)
        slice_start_position = max((self.window_size + 1) - length, 0)
        slice_end_position = slice_start_position + 2 * length - 1
        if pad_length > 0:
            padded_relative_embeddings = F.pad(relative_embeddings, [0, 0, pad_length, pad_length, 0, 0])
        else:
            padded_relative_embeddings = relative_embeddings
        used_relative_embeddings = padded_relative_embeddings[:, slice_start_position:slice_end_position]
        return used_relative_embeddings

    @staticmethod
    def _relative_position_to_absolute_position(x):
        batch, heads, length, _ = x.size()
        x = F.pad(x, [0, 1, 0, 0, 0, 0, 0, 0])
        x_flat = x.view([batch, heads, length * 2 * length])
        x_flat = F.pad(x_flat, [0, length - 1, 0, 0, 0, 0])
        x_final = x_flat.view([batch, heads, length + 1, 2 * length - 1])[:, :, :length, length - 1:]
        return x_final

    @staticmethod
    def _absolute_position_to_relative_position(x):
        batch, heads, length, _ = x.size()
        x = F.pad(x, [0, length - 1, 0, 0, 0, 0, 0, 0])
        x_flat = x.view([batch, heads, length ** 2 + length * (length - 1)])
        x_flat = F.pad(x_flat, [length, 0, 0, 0, 0, 0])
        x_final = x_flat.view([batch, heads, length, 2 * length])[:, :, :, 1:]
        return x_final


class FFN(nn.Module):
    """Feed-forward network with Conv1d layers (matching RVC checkpoint)."""

    def __init__(self, in_channels, out_channels, filter_channels, kernel_size, p_dropout=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.filter_channels = filter_channels
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout

        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x, x_mask):
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        return x * x_mask


class Encoder768(nn.Module):
    """
    Transformer-style encoder with relative-position multi-head self-attention.
    
    Architecture matches official RVC v2 pretrained checkpoint structure:
    - attn_layers: MultiHeadAttentionRVC with Conv1d projections
    - norm_layers_1, norm_layers_2: LayerNormRVC with gamma/beta params
    - ffn_layers: FFN with Conv1d layers
    """

    def __init__(self, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, window_size=10):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers

        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)

        for _ in range(n_layers):
            self.attn_layers.append(
                MultiHeadAttentionRVC(hidden_channels, hidden_channels, n_heads, p_dropout, window_size)
            )
            self.norm_layers_1.append(LayerNormRVC(hidden_channels))
            self.ffn_layers.append(
                FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout)
            )
            self.norm_layers_2.append(LayerNormRVC(hidden_channels))

    def forward(self, x, x_mask):
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for i in range(self.n_layers):
            y = self.attn_layers[i](x, x, attn_mask)
            y = self.drop(y)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            y = self.drop(y)
            x = self.norm_layers_2[i](x + y)
        x = x * x_mask
        return x


# ============================================================
# Multi-Period Discriminator
# ============================================================

class DiscriminatorS(nn.Module):
    """Scale-based discriminator using 1D convolutions with grouped channels."""

    def __init__(self, use_spectral_norm=False):
        super().__init__()
        norm_f = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList([
            norm_f(nn.Conv1d(1, 16, 15, 1, padding=7)),
            norm_f(nn.Conv1d(16, 64, 41, 4, groups=4, padding=20)),
            norm_f(nn.Conv1d(64, 256, 41, 4, groups=16, padding=20)),
            norm_f(nn.Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
            norm_f(nn.Conv1d(1024, 1024, 41, 4, groups=256, padding=20)),
            norm_f(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
        ])
        self.conv_post = norm_f(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        for conv in self.convs:
            x = conv(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class DiscriminatorP(nn.Module):
    """Single period discriminator using 2D convolutions."""

    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3):
        super().__init__()
        self.period = period
        padding = (kernel_size - 1) // 2

        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (kernel_size, 1), (stride, 1), (padding, 0))),
            weight_norm(nn.Conv2d(32, 128, (kernel_size, 1), (stride, 1), (padding, 0))),
            weight_norm(nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), (padding, 0))),
            weight_norm(nn.Conv2d(512, 1024, (kernel_size, 1), (stride, 1), (padding, 0))),
            weight_norm(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, (padding, 0))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, (1, 0)))

    def forward(self, x):
        fmap = []
        b, c, t = x.shape
        # Pad and reshape to period
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)

        for conv in self.convs:
            x = conv(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class MultiPeriodDiscriminator(nn.Module):
    """
    Combined multi-period + multi-scale discriminator.
    
    Matches the pretrained f0D40k.pth structure:
    - discriminators.0: DiscriminatorS (scale-based, Conv1d)
    - discriminators.1-8: DiscriminatorP (period-based, Conv2d) for 8 periods
    """

    def __init__(self, periods: list = None):
        super().__init__()
        if periods is None:
            periods = [2, 3, 5, 7, 11, 17, 23, 37]
        self.discriminators = nn.ModuleList()
        self.discriminators.append(DiscriminatorS())  # Index 0
        for p in periods:
            self.discriminators.append(DiscriminatorP(p))  # Index 1-8

    def forward(self, y, y_hat):
        y_d_rs = []
        y_d_gs = []
        fmap_rs = []
        fmap_gs = []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs
