"""
Voice X AI — RMVPE Pitch Extractor

Extracts the fundamental frequency (F0) pitch contour from audio using
the RMVPE (Robust Model for Vocal Pitch Estimation) algorithm.

RMVPE is preferred over older methods (crepe, harvest) because:
- No micro pitch-wobble artifacts
- Fast inference
- Robust to noise
- Handles unvoiced regions cleanly

The extracted F0 contour preserves the source speaker's intonation, rhythm,
and emotion — only the timbre is changed during voice conversion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import numpy as np
from pathlib import Path
from typing import Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings


# --- RMVPE Model Architecture ---
# Adapted from the RVC Project's RMVPE implementation


class BiGRU(nn.Module):
    """Bidirectional GRU layer for sequence modeling."""

    def __init__(self, input_features: int, hidden_features: int, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(
            input_features,
            hidden_features,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class ConvBlockRes(nn.Module):
    """Convolutional block with residual connection."""

    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1, bias=True)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.shortcut(x)


class ResEncoderBlock(nn.Module):
    """Encoder block with residual convolutions and max pooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple,
        n_blocks: int = 1,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.n_blocks = n_blocks
        self.conv = nn.ModuleList()
        self.conv.append(ConvBlockRes(in_channels, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
        self.kernel_size = kernel_size
        if self.kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> tuple:
        for conv_block in self.conv:
            x = conv_block(x)
        if self.kernel_size is not None:
            return x, self.pool(x)
        return x


class Encoder(nn.Module):
    """Multi-scale convolutional encoder."""

    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple,
        n_blocks: int,
        out_channels: int = 16,
        momentum: float = 0.01,
    ):
        super().__init__()
        self.n_encoders = n_encoders
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        self.latent_channels = []

        # Track the input/output channel dimensions dynamically to define self.out_channel correctly
        curr_in = in_channels
        curr_out = out_channels
        for i in range(self.n_encoders):
            self.layers.append(
                ResEncoderBlock(
                    curr_in if i == 0 else curr_out // 2,
                    curr_out,
                    kernel_size,
                    n_blocks,
                    momentum=momentum,
                )
            )
            self.latent_channels.append(curr_out)
            curr_in = curr_out
            curr_out *= 2

        self.out_channel = curr_out  # Storing final channel count (e.g. 512)

    def forward(self, x: torch.Tensor) -> tuple:
        concat_tensors = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            concat_tensors.append(t)
        return x, concat_tensors


class Intermediate(nn.Module):
    """Intermediate layer between encoder and decoder."""

    def __init__(self, in_channels: int, out_channels: int, n_inters: int, n_blocks: int, momentum: float = 0.01):
        super().__init__()
        self.n_inters = n_inters
        self.layers = nn.ModuleList()
        self.layers.append(ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum))
        for _ in range(self.n_inters - 1):
            self.layers.append(ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    """Decoder block with upsampling and residual convolutions."""

    def __init__(self, in_channels: int, out_channels: int, stride: tuple, n_blocks: int = 1, momentum: float = 0.01):
        super().__init__()
        self.n_blocks = n_blocks
        out_padding = (0 if stride[0] == 1 else 1, 0 if stride[1] == 1 else 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                (3, 3),  # Kernel size is fixed to 3x3 in standard RMVPE
                stride=stride,
                padding=1,
                output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList()
        self.conv2.append(ConvBlockRes(out_channels * 2, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x: torch.Tensor, concat_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        # Handle size mismatches from pooling
        if x.shape != concat_tensor.shape:
            x = F.pad(x, (0, concat_tensor.shape[-1] - x.shape[-1], 0, concat_tensor.shape[-2] - x.shape[-2]))
        x = torch.cat((x, concat_tensor), dim=1)
        for conv_block in self.conv2:
            x = conv_block(x)
        return x


class Decoder(nn.Module):
    """Multi-scale convolutional decoder."""

    def __init__(self, in_channels: int, n_decoders: int, stride: tuple, n_blocks: int, out_channels: int = 16, momentum: float = 0.01):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(n_decoders):
            in_ch = in_channels if i == 0 else out_channels * (2 ** (n_decoders - i))
            out_ch = out_channels * (2 ** (n_decoders - 1 - i))
            self.layers.append(ResDecoderBlock(in_ch, out_ch, stride, n_blocks, momentum))

    def forward(self, x: torch.Tensor, concat_tensors: list) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, concat_tensors[-1 - i])
        return x


class DeepUnet(nn.Module):
    """Deep U-Net architecture for pitch estimation."""

    def __init__(
        self,
        kernel_size: tuple,
        n_blocks: int,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ):
        super().__init__()
        self.encoder = Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2,
            self.encoder.out_channel,
            inter_layers,
            n_blocks,
        )
        self.decoder = Decoder(
            self.encoder.out_channel,
            en_de_layers,
            kernel_size,
            n_blocks,
            en_out_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, concat_tensors = self.encoder(x)
        x = self.intermediate(x)
        x = self.decoder(x, concat_tensors)
        return x


class E2E(nn.Module):
    """End-to-end RMVPE model: DeepUnet + BiGRU + output projection."""

    def __init__(self, n_blocks: int, n_gru: int, kernel_size: tuple, en_de_layers: int = 5, inter_layers: int = 4, in_channels: int = 1, en_out_channels: int = 16):
        super().__init__()
        self.unet = DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))

        if n_gru:
            self.fc = nn.Sequential(
                BiGRU(3 * 128, 256, n_gru),
                nn.Linear(512, 360),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(3 * 128, 360),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        x = self.fc(x)
        return x


# --- Pitch Extractor Wrapper ---


class PitchExtractor:
    """
    RMVPE-based F0 pitch contour extractor.
    
    Extracts the fundamental frequency at each time step, preserving
    the speaker's natural intonation, rhythm, and emotional expression.
    """

    # Constants from RMVPE
    MEL_FMIN = 30
    MEL_FMAX = 8000
    N_MELS = 128
    N_FFT = 1024
    HOP_LENGTH = 160
    SAMPLE_RATE = 16000  # RMVPE operates at 16kHz
    CENTS_MAPPING = 20 * np.arange(360) + 1997.3794084376191

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.device = torch.device(device or settings.device)
        self.model_path = Path(model_path or settings.rmvpe_path)
        self.model = None
        self._loaded = False

    def load(self):
        """Load the RMVPE model."""
        if self._loaded:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"RMVPE checkpoint not found at {self.model_path}. "
                f"Run: python scripts/download_models.py"
            )

        print(f"[PitchExtractor] Loading RMVPE from {self.model_path}...")

        self.model = E2E(4, 1, (2, 2))

        ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            self.model.load_state_dict(ckpt["model"])
        else:
            self.model.load_state_dict(ckpt)

        self.model = self.model.to(self.device)
        self.model.eval()

        self._loaded = True
        print(f"[PitchExtractor] RMVPE loaded on {self.device}")

    def _compute_mel(self, audio: torch.Tensor) -> torch.Tensor:
        """Compute mel spectrogram for RMVPE input."""
        mel_transform = torch.nn.Sequential(
            torchaudio.transforms.MelSpectrogram(
                sample_rate=self.SAMPLE_RATE,
                n_fft=self.N_FFT,
                hop_length=self.HOP_LENGTH,
                n_mels=self.N_MELS,
                f_min=self.MEL_FMIN,
                f_max=self.MEL_FMAX,
            ).to(self.device),
        )

        mel = mel_transform(audio)
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return mel

    def _decode_pitch(self, output: torch.Tensor, threshold: float = 0.006) -> np.ndarray:
        """
        Decode RMVPE output probabilities to F0 values in Hz.
        
        Uses center-of-mass decoding for sub-bin accuracy.
        """
        output = output.squeeze(0).cpu().numpy()  # [T, 360]

        # Find frames where voice is detected
        f0 = np.zeros(output.shape[0], dtype=np.float64)

        for i in range(output.shape[0]):
            probs = output[i]

            # Check if any pitch bin exceeds threshold
            if probs.max() < threshold:
                f0[i] = 0.0  # Unvoiced
                continue

            # Weighted average of top probabilities for sub-bin accuracy
            idx = np.argmax(probs)
            start = max(0, idx - 4)
            end = min(360, idx + 5)

            relevant_probs = probs[start:end]
            relevant_cents = self.CENTS_MAPPING[start:end]

            # Center-of-mass decoding
            weight_sum = relevant_probs.sum()
            if weight_sum > 0:
                cents = np.sum(relevant_probs * relevant_cents) / weight_sum
                f0[i] = 10 * (2 ** (cents / 1200))  # Cents to Hz
            else:
                f0[i] = 0.0

        return f0

    def extract(
        self,
        audio: np.ndarray,
        sr: int = None,
        threshold: float = 0.006,
    ) -> np.ndarray:
        """
        Extract F0 pitch contour from audio.
        
        Args:
            audio: Input audio as float32 numpy array
            sr: Sample rate (default: settings.sample_rate)
            threshold: Voice detection threshold
            
        Returns:
            F0 array in Hz, with 0.0 for unvoiced frames
        """
        if not self._loaded:
            self.load()

        if sr is None:
            sr = settings.sample_rate

        # Convert to tensor
        if isinstance(audio, np.ndarray):
            audio_tensor = torch.from_numpy(audio).float()
        else:
            audio_tensor = audio.float()

        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)

        # Resample to 16kHz for RMVPE
        if sr != self.SAMPLE_RATE:
            import torchaudio
            resampler = torchaudio.transforms.Resample(sr, self.SAMPLE_RATE)
            audio_tensor = resampler(audio_tensor)

        audio_tensor = audio_tensor.to(self.device)

        # Compute mel spectrogram
        mel = self._compute_mel(audio_tensor)

        # Run through model
        with torch.no_grad():
            output = self.model(mel)

        # Decode to F0 values
        f0 = self._decode_pitch(output, threshold)

        return f0

    def extract_from_file(self, audio_path: str) -> np.ndarray:
        """Extract F0 from an audio file."""
        import soundfile as sf
        audio, sr = sf.read(audio_path, dtype="float32")
        return self.extract(audio, sr)

    def f0_to_coarse(self, f0: np.ndarray, f0_bin: int = 256, f0_max: float = 1100.0, f0_min: float = 50.0) -> np.ndarray:
        """
        Convert F0 values to coarse (quantized) representation for RVC model input.
        
        Maps continuous F0 values to discrete bins on a log scale.
        """
        f0_mel_min = 1127 * np.log(1 + f0_min / 700)
        f0_mel_max = 1127 * np.log(1 + f0_max / 700)

        # Convert to mel scale
        f0_mel = np.where(f0 > 0, 1127 * np.log(1 + f0 / 700), 0)

        # Normalize to [1, f0_bin-1]
        f0_mel = np.where(
            f0_mel > 0,
            (f0_mel - f0_mel_min) * (f0_bin - 2) / (f0_mel_max - f0_mel_min) + 1,
            0,
        )

        f0_coarse = np.clip(np.round(f0_mel), 0, f0_bin - 1).astype(np.int64)
        return f0_coarse

    def unload(self):
        """Unload the model to free memory."""
        if self._loaded:
            del self.model
            self.model = None
            self._loaded = False
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            print("[PitchExtractor] RMVPE model unloaded")
