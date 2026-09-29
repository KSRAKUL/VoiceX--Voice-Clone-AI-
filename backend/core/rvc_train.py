"""
Voice X AI — RVC Training Pipeline

Fine-tunes a pretrained RVC v2 model on target voice audio to learn
the target speaker's timbre.

Training workflow:
1. Load preprocessed target audio chunks
2. Extract HuBERT features + RMVPE pitch for each chunk
3. Create PyTorch Dataset and DataLoader
4. Initialize from pretrained v2 weights (f0G40k.pth, f0D40k.pth)
5. Train with adversarial + reconstruction losses
6. Save fine-tuned model + build FAISS index
7. Track progress for status reporting

Key quality notes:
- Default 200-300 epochs — overtraining causes robotic/buzzy output
- The model learns the target voice's timbre, NOT its speech content
- FAISS index is built after training for retrieval during inference
"""

import os
import json
import time
import threading
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Callable
from enum import Enum

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
import soundfile as sf

try:
    from config import settings
except ImportError:
    from backend.config import settings
from core.content_extractor import ContentExtractor
from core.pitch_extractor import PitchExtractor
from core.rvc_model import SynthesizerTrnMs768NSFsid, MultiPeriodDiscriminator
from core.faiss_index import build_index_for_target


class TrainingStatus(str, Enum):
    """Training job status enum."""
    QUEUED = "queued"
    PREPROCESSING = "preprocessing"
    EXTRACTING_FEATURES = "extracting_features"
    TRAINING = "training"
    BUILDING_INDEX = "building_index"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TrainingProgress:
    """Tracks training job progress for status reporting."""
    target_id: str
    status: TrainingStatus = TrainingStatus.QUEUED
    current_epoch: int = 0
    total_epochs: int = 0
    current_loss_g: float = 0.0
    current_loss_d: float = 0.0
    started_at: float = 0.0
    updated_at: float = 0.0
    error_message: str = ""
    model_path: str = ""

    @property
    def elapsed_seconds(self) -> float:
        if self.started_at == 0:
            return 0
        return time.time() - self.started_at

    @property
    def eta_seconds(self) -> float:
        if self.current_epoch == 0 or self.total_epochs == 0:
            return 0
        elapsed = self.elapsed_seconds
        rate = elapsed / self.current_epoch
        remaining = self.total_epochs - self.current_epoch
        return rate * remaining

    def to_dict(self) -> dict:
        return {
            "target_id": self.target_id,
            "status": self.status.value,
            "current_epoch": self.current_epoch,
            "total_epochs": self.total_epochs,
            "loss_g": round(self.current_loss_g, 6),
            "loss_d": round(self.current_loss_d, 6),
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "eta_seconds": round(self.eta_seconds, 1),
            "error_message": self.error_message,
            "model_path": self.model_path,
        }


# Global training progress tracker
_training_jobs: dict[str, TrainingProgress] = {}
_training_lock = threading.Lock()


def get_training_progress(target_id: str) -> Optional[TrainingProgress]:
    """Get the current training progress for a target voice."""
    with _training_lock:
        return _training_jobs.get(target_id)


def _update_progress(target_id: str, **kwargs):
    """Update training progress fields."""
    with _training_lock:
        if target_id in _training_jobs:
            for key, value in kwargs.items():
                setattr(_training_jobs[target_id], key, value)
            _training_jobs[target_id].updated_at = time.time()


# ============================================================
# Training Dataset
# ============================================================

class VoiceDataset(Dataset):
    """
    Dataset of preprocessed target voice chunks with extracted features.
    
    Each sample contains:
    - HuBERT features (768-dim content representation)
    - F0 pitch contour (coarse + continuous)
    - Spectrogram (training target for reconstruction loss)
    """

    def __init__(self, features_list: list[dict]):
        self.features = features_list

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        item = self.features[idx]
        return {
            "phone": item["phone"],       # [T, 768]
            "pitch": item["pitch"],       # [T] coarse
            "pitchf": item["pitchf"],     # [T] continuous F0
            "spec": item["spec"],         # [C, T] spectrogram
            "wav": item["wav"],           # [samples] audio
        }


def _collate_fn(batch):
    """Custom collation that pads sequences to the same length."""
    # Find max lengths
    max_phone_len = max(b["phone"].shape[0] for b in batch)
    max_spec_len = max(b["spec"].shape[1] for b in batch)
    max_wav_len = max(b["wav"].shape[0] for b in batch)

    phones = []
    pitches = []
    pitchfs = []
    specs = []
    wavs = []
    phone_lengths = []
    spec_lengths = []

    for b in batch:
        pl = b["phone"].shape[0]
        sl = b["spec"].shape[1]
        wl = b["wav"].shape[0]

        # Pad phone features
        phone_pad = torch.zeros(max_phone_len, 768)
        phone_pad[:pl] = b["phone"]
        phones.append(phone_pad)
        phone_lengths.append(pl)

        # Pad pitch
        pitch_pad = torch.zeros(max_phone_len, dtype=torch.long)
        pitch_pad[:pl] = b["pitch"]
        pitches.append(pitch_pad)

        pitchf_pad = torch.zeros(max_phone_len)
        pitchf_pad[:pl] = b["pitchf"]
        pitchfs.append(pitchf_pad)

        # Pad spec
        spec_pad = torch.zeros(b["spec"].shape[0], max_spec_len)
        spec_pad[:, :sl] = b["spec"]
        specs.append(spec_pad)
        spec_lengths.append(sl)

        # Pad wav
        wav_pad = torch.zeros(max_wav_len)
        wav_pad[:wl] = b["wav"]
        wavs.append(wav_pad)

    return {
        "phone": torch.stack(phones),
        "phone_lengths": torch.tensor(phone_lengths),
        "pitch": torch.stack(pitches),
        "pitchf": torch.stack(pitchfs),
        "spec": torch.stack(specs),
        "spec_lengths": torch.tensor(spec_lengths),
        "wav": torch.stack(wavs),
    }


# ============================================================
# Feature Extraction for Training
# ============================================================

def _extract_training_features(
    chunk_paths: list[Path],
    content_extractor: ContentExtractor,
    pitch_extractor: PitchExtractor,
    target_id: str,
) -> tuple[list[dict], np.ndarray]:
    """
    Extract HuBERT features and pitch from all training chunks.
    
    Returns:
        Tuple of (features_list for Dataset, all_features for FAISS index)
    """
    _update_progress(target_id, status=TrainingStatus.EXTRACTING_FEATURES)

    features_list = []
    all_hubert_features = []

    for i, chunk_path in enumerate(chunk_paths):
        # Load chunk audio
        audio, sr = sf.read(str(chunk_path), dtype="float32")

        # Extract HuBERT content features (originally 50 Hz)
        phone = content_extractor.extract(audio, sr)  # [1, T, 768]
        # Upsample content features to 100 Hz using linear interpolation
        phone = F.interpolate(
            phone.permute(0, 2, 1),
            scale_factor=2.0,
            mode="linear",
            align_corners=False,
        ).permute(0, 2, 1)
        phone = phone.squeeze(0).cpu()  # [T_upsampled, 768]

        # Extract pitch (extracted by RMVPE at 100 Hz)
        f0 = pitch_extractor.extract(audio, sr)  # [T_pitch]

        # Compute spectrogram for reconstruction loss
        audio_tensor = torch.from_numpy(audio).float()
        spec = torchaudio.transforms.Spectrogram(
            n_fft=2048,
            hop_length=settings.hop_length,
            win_length=2048,
            power=1,
        )(audio_tensor.unsqueeze(0)).squeeze(0)  # [freq_bins, T_spec]

        # Strictly align feature sequence lengths across phone, pitch, and spectrogram
        min_len = min(phone.shape[0], spec.shape[1], len(f0))
        if min_len < 16:
            print(f'  [Warning] Skipping chunk {chunk_path.name}: too short ({min_len} frames)')
            continue

        phone = phone[:min_len]
        f0 = f0[:min_len]
        f0_coarse = pitch_extractor.f0_to_coarse(f0)[:min_len]
        spec = spec[:, :min_len]
        audio_tensor = audio_tensor[:min_len * settings.hop_length]

        # Store features
        features_list.append({
            "phone": phone,
            "pitch": torch.from_numpy(f0_coarse).long(),
            "pitchf": torch.from_numpy(f0).float(),
            "spec": spec,
            "wav": audio_tensor,
        })

        # Collect for FAISS index
        all_hubert_features.append(phone.numpy())

        if (i + 1) % 10 == 0:
            print(f"  Extracted features: {i + 1}/{len(chunk_paths)}")

    # Concatenate all features for FAISS
    all_features = np.concatenate(all_hubert_features, axis=0)

    return features_list, all_features


# ============================================================
# Loss Functions
# ============================================================

def _generator_loss(disc_outputs):
    """Generator adversarial loss."""
    loss = 0
    for dg in disc_outputs:
        loss += torch.mean((1 - dg) ** 2)
    return loss


def _discriminator_loss(disc_real_outputs, disc_generated_outputs):
    """Discriminator adversarial loss."""
    loss = 0
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg ** 2)
        loss += r_loss + g_loss
    return loss


def _feature_matching_loss(fmap_r, fmap_g):
    """Feature matching loss between real and generated feature maps."""
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss += torch.mean(torch.abs(rl.detach() - gl))
    return loss * 2


def _kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    """KL divergence loss between posterior and prior."""
    kl = logs_p - logs_q - 0.5 + 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    return kl / torch.sum(z_mask)


# ============================================================
# Main Training Function
# ============================================================

def train_target_voice(
    target_id: str,
    chunk_paths: list[Path],
    epochs: int = None,
    batch_size: int = None,
    learning_rate: float = None,
):
    """
    Fine-tune an RVC v2 model on target voice audio.
    
    This is the main training entry point. It:
    1. Extracts features from all chunks
    2. Initializes from pretrained weights
    3. Trains for the specified number of epochs
    4. Saves the fine-tuned model
    5. Builds the FAISS retrieval index
    
    Args:
        target_id: Target voice identifier
        chunk_paths: Paths to preprocessed audio chunks
        epochs: Number of training epochs (default from config)
        batch_size: Training batch size (default from config)
        learning_rate: Learning rate (default from config)
    """
    if epochs is None:
        epochs = settings.default_epochs
    if batch_size is None:
        batch_size = settings.batch_size
    if learning_rate is None:
        learning_rate = settings.learning_rate

    device = settings.torch_device

    # Initialize progress tracking
    with _training_lock:
        _training_jobs[target_id] = TrainingProgress(
            target_id=target_id,
            total_epochs=epochs,
            started_at=time.time(),
        )

    try:
        # Optimize PyTorch CPU execution threads to speed up training on CPU-only laptops
        if device.type == "cpu":
            import multiprocessing
            num_cores = multiprocessing.cpu_count()
            threads = max(1, num_cores - 1)
            torch.set_num_threads(threads)
            print(f"  [CPU Optimization] Set torch num_threads to {threads} (total cores: {num_cores})")

        # --- Step 1: Feature Extraction ---
        _update_progress(target_id, status=TrainingStatus.PREPROCESSING)
        print(f"\n[Training] Starting training for target: {target_id}")
        print(f"  Chunks: {len(chunk_paths)}, Epochs: {epochs}, Batch: {batch_size}")

        content_extractor = ContentExtractor(device=str(device))
        content_extractor.load()
        pitch_extractor = PitchExtractor(device=str(device))
        pitch_extractor.load()

        features_list, all_features = _extract_training_features(
            chunk_paths, content_extractor, pitch_extractor, target_id
        )

        # Free feature extraction models during training
        content_extractor.unload()
        pitch_extractor.unload()

        if len(features_list) == 0:
            raise ValueError("No training features extracted — check audio quality")

        # --- Step 2: Build Dataset ---
        dataset = VoiceDataset(features_list)
        dataloader = DataLoader(
            dataset,
            batch_size=min(batch_size, len(dataset)),
            shuffle=True,
            collate_fn=_collate_fn,
            drop_last=False,
            num_workers=0,
        )

        # --- Step 3: Initialize Models ---
        _update_progress(target_id, status=TrainingStatus.TRAINING)

        # Generator
        net_g = SynthesizerTrnMs768NSFsid(sr=settings.sample_rate).to(device)
        if settings.pretrained_g_path.exists():
            print(f"  Loading pretrained generator: {settings.pretrained_g_path}")
            state = torch.load(str(settings.pretrained_g_path), map_location=device, weights_only=False)
            if "model" in state:
                state = state["model"]
            # Load with strict=False to handle minor architecture differences
            net_g.load_state_dict(state, strict=False)

        # Discriminator
        net_d = MultiPeriodDiscriminator().to(device)
        if settings.pretrained_d_path.exists():
            print(f"  Loading pretrained discriminator: {settings.pretrained_d_path}")
            state = torch.load(str(settings.pretrained_d_path), map_location=device, weights_only=False)
            if "model" in state:
                state = state["model"]
            net_d.load_state_dict(state, strict=False)

        # Optimizers
        optim_g = torch.optim.AdamW(net_g.parameters(), lr=learning_rate, betas=(0.8, 0.99), eps=1e-9)
        optim_d = torch.optim.AdamW(net_d.parameters(), lr=learning_rate, betas=(0.8, 0.99), eps=1e-9)

        # Learning rate scheduler
        scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=0.999875)
        scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=0.999875)

        # --- Step 4: Training Loop ---
        print(f"\n  Starting training loop...")
        net_g.train()
        net_d.train()

        speaker_id = torch.LongTensor([0]).to(device)  # Single speaker
        mel_spec_tf = torchaudio.transforms.Spectrogram(n_fft=1024, hop_length=256, power=1).to(device)

        for epoch in range(1, epochs + 1):
            epoch_loss_g = 0.0
            epoch_loss_d = 0.0
            n_batches = 0

            for batch in dataloader:
                # Move to device
                phone = batch["phone"].to(device)
                phone_lengths = batch["phone_lengths"].to(device)
                pitch = batch["pitch"].to(device)
                pitchf = batch["pitchf"].to(device)
                spec = batch["spec"].to(device)
                spec_lengths = batch["spec_lengths"].to(device)
                wav = batch["wav"].unsqueeze(1).to(device)  # [B, 1, samples]

                # Speaker IDs (single speaker for voice conversion)
                ds = speaker_id.expand(phone.shape[0])

                # --- Generator Forward ---
                y_hat, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = \
                    net_g(phone, phone_lengths, pitch, pitchf, spec, spec_lengths, ds)

                # Slice real audio to match generated segments
                mel_len = y_hat.shape[2]
                y_slice = torch.zeros_like(y_hat)
                for b_idx in range(wav.shape[0]):
                    start = ids_slice[b_idx] * settings.hop_length
                    end = start + mel_len
                    if end <= wav.shape[2]:
                        y_slice[b_idx] = wav[b_idx, :, start:end]
                    else:
                        chunk_part = wav[b_idx, :, start:wav.shape[2]]
                        y_slice[b_idx, :, :chunk_part.shape[1]] = chunk_part

                # --- Discriminator ---
                y_d_rs, y_d_gs, fmap_rs, fmap_gs = net_d(y_slice, y_hat.detach())
                loss_d = _discriminator_loss(y_d_rs, y_d_gs)

                optim_d.zero_grad()
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(net_d.parameters(), max_norm=1.0)
                optim_d.step()

                # --- Generator ---
                y_d_rs, y_d_gs, fmap_rs, fmap_gs = net_d(y_slice, y_hat)
                loss_gen = _generator_loss(y_d_gs)
                loss_fm = _feature_matching_loss(fmap_rs, fmap_gs)
                loss_kl = _kl_loss(z_p, logs_q, m_p, logs_p, y_mask)

                # Mel reconstruction loss
                loss_mel = F.l1_loss(
                    mel_spec_tf(y_slice.squeeze(1)),
                    mel_spec_tf(y_hat.squeeze(1)),
                ) * 45

                loss_g = loss_gen + loss_fm + loss_mel + loss_kl

                optim_g.zero_grad()
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(net_g.parameters(), max_norm=1.0)
                optim_g.step()

                epoch_loss_g += loss_g.item()
                epoch_loss_d += loss_d.item()
                n_batches += 1

            # Update schedulers
            scheduler_g.step()
            scheduler_d.step()

            # Average losses
            avg_loss_g = epoch_loss_g / max(n_batches, 1)
            avg_loss_d = epoch_loss_d / max(n_batches, 1)

            # Update progress
            _update_progress(
                target_id,
                current_epoch=epoch,
                current_loss_g=avg_loss_g,
                current_loss_d=avg_loss_d,
            )

            # Log progress
            if epoch % 10 == 0 or epoch == 1:
                progress = get_training_progress(target_id)
                eta = progress.eta_seconds if progress else 0
                print(
                    f"  Epoch {epoch}/{epochs} | "
                    f"G_loss: {avg_loss_g:.4f} | D_loss: {avg_loss_d:.4f} | "
                    f"ETA: {eta:.0f}s"
                )

            # Save checkpoint
            if epoch % settings.save_every_epoch == 0 or epoch == epochs:
                _save_model(net_g, target_id, epoch)

        # --- Step 5: Build FAISS Index ---
        _update_progress(target_id, status=TrainingStatus.BUILDING_INDEX)
        print(f"\n  Building FAISS retrieval index...")

        _, index_path, features_path = build_index_for_target(target_id, all_features)

        # Save final model
        model_path = _save_model(net_g, target_id, epochs, is_final=True)

        # --- Step 6: Done! ---
        _update_progress(
            target_id,
            status=TrainingStatus.COMPLETED,
            model_path=str(model_path),
        )
        print(f"\n  ✓ Training complete for {target_id}!")
        print(f"    Model: {model_path}")
        print(f"    Index: {index_path}")

    except Exception as e:
        _update_progress(
            target_id,
            status=TrainingStatus.FAILED,
            error_message=str(e),
        )
        print(f"\n  ✗ Training failed for {target_id}: {e}")
        raise


def _save_model(net_g: nn.Module, target_id: str, epoch: int, is_final: bool = False) -> Path:
    """Save a model checkpoint."""
    models_dir = Path(settings.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if is_final:
        path = models_dir / f"{target_id}.pth"
    else:
        path = models_dir / f"{target_id}_epoch{epoch}.pth"

    torch.save(
        {
            "model": net_g.state_dict(),
            "target_id": target_id,
            "epoch": epoch,
            "config": {
                "sample_rate": settings.sample_rate,
                "model_type": "SynthesizerTrnMs768NSFsid",
            },
        },
        str(path),
    )

    return path


def start_training_async(
    target_id: str,
    chunk_paths: list[Path],
    epochs: int = None,
    batch_size: int = None,
) -> TrainingProgress:
    """
    Start a training job in a background thread.
    
    Returns immediately with a TrainingProgress object that can be
    polled via get_training_progress().
    """
    progress = TrainingProgress(
        target_id=target_id,
        total_epochs=epochs or settings.default_epochs,
    )

    with _training_lock:
        _training_jobs[target_id] = progress

    thread = threading.Thread(
        target=train_target_voice,
        args=(target_id, chunk_paths, epochs, batch_size),
        daemon=True,
    )
    thread.start()

    return progress
