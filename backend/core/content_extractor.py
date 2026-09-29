"""
Voice X AI — HuBERT Content Feature Extractor

Extracts speaker-independent linguistic/phonetic content from audio using
the HuBERT (Hidden-Unit BERT) model. These features capture *what* is being
said, independent of *who* is saying it.

RVC v2 uses 768-dimensional features from HuBERT base.

Note: HuBERT operates at 16kHz internally, so audio is resampled from
40kHz before extraction.
"""

import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings


class ContentExtractor:
    """
    HuBERT-based content feature extractor.
    
    Loads the pretrained HuBERT base model and extracts 768-dim features
    that represent the linguistic content of speech.
    """

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize the HuBERT content extractor.
        
        Args:
            model_path: Path to hubert_base.pt checkpoint
            device: Device to run on ('cuda' or 'cpu')
        """
        self.device = torch.device(device or settings.device)
        self.model_path = Path(model_path or settings.hubert_path)
        self.model = None
        self._loaded = False

    def load(self):
        """Load the HuBERT model. Called lazily on first use or explicitly."""
        if self._loaded:
            return

        print(f"[ContentExtractor] Loading HuBERT model on {self.device}...")

        # 1. Try Hugging Face transformers (super robust, does not require compiling C++ fairseq)
        try:
            from transformers import HubertModel
            print("[ContentExtractor] Loading facebook/hubert-base-ls960 via Hugging Face transformers...")
            self.model = HubertModel.from_pretrained("facebook/hubert-base-ls960")
            self.model = self.model.to(self.device)
            self.model.eval()
            self._is_transformers = True
            self._is_fairseq = False
            self._loaded = True
            print(f"[ContentExtractor] HuBERT loaded successfully via transformers on {self.device}")
            return
        except (ImportError, Exception) as e:
            print(f"[ContentExtractor] Hugging Face transformers loading failed ({e}), trying fairseq...")

        # 2. Check if local file exists before trying local loaders
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"HuBERT checkpoint not found at {self.model_path} and Hugging Face transformers fallback failed. "
                f"Run: python scripts/download_models.py"
            )

        print(f"[ContentExtractor] Loading HuBERT from local checkpoint {self.model_path}...")

        try:
            # Try loading via fairseq (standard RVC approach)
            from fairseq import checkpoint_utils

            models, _, _ = checkpoint_utils.load_model_ensemble_and_task(
                [str(self.model_path)],
                suffix="",
            )
            self.model = models[0]
            self.model = self.model.to(self.device)
            self.model.eval()
            self._is_fairseq = True
            self._is_transformers = False

        except (ImportError, Exception) as e:
            print(f"[ContentExtractor] fairseq loading failed ({e}), using torch.load fallback...")
            # Fallback: load via torch directly
            self.model = torch.load(
                str(self.model_path),
                map_location=self.device,
                weights_only=False,
            )
            if hasattr(self.model, "eval"):
                self.model.eval()
            self._is_fairseq = False
            self._is_transformers = False

        self._loaded = True
        print(f"[ContentExtractor] HuBERT loaded on {self.device}")

    def extract(
        self,
        audio: np.ndarray,
        sr: int = None,
    ) -> torch.Tensor:
        """
        Extract 768-dim content features from audio.
        
        Args:
            audio: Input audio as float32 numpy array (at 40kHz or any SR)
            sr: Sample rate of input audio (default: settings.sample_rate)
            
        Returns:
            Tensor of shape [1, T, 768] where T = number of time frames
        """
        if not self._loaded:
            self.load()

        if sr is None:
            sr = settings.sample_rate

        # Convert to torch tensor
        if isinstance(audio, np.ndarray):
            audio_tensor = torch.from_numpy(audio).float()
        else:
            audio_tensor = audio.float()

        # Ensure correct shape: [1, samples]
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)

        # Resample to 16kHz (HuBERT's native sample rate)
        if sr != settings.hubert_sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=settings.hubert_sample_rate,
            )
            audio_tensor = resampler(audio_tensor)

        # Move to device
        audio_tensor = audio_tensor.to(self.device)

        # Extract features
        with torch.no_grad():
            if getattr(self, "_is_transformers", False):
                # Transformers interface (facebook/hubert-base-ls960)
                outputs = self.model(audio_tensor)
                features = outputs.last_hidden_state
            elif getattr(self, "_is_fairseq", False):
                # Fairseq model interface
                padding_mask = torch.zeros_like(audio_tensor, dtype=torch.bool)
                inputs = {
                    "source": audio_tensor,
                    "padding_mask": padding_mask,
                    "output_layer": 12,  # Use last layer for 768-dim features
                }
                logits = self.model.extract_features(**inputs)

                # logits is typically a tuple (features, padding_mask)
                if isinstance(logits, tuple):
                    features = logits[0]
                else:
                    features = logits
            else:
                # Direct model call (fallback)
                features = self.model(audio_tensor)
                if isinstance(features, tuple):
                    features = features[0]

        # Ensure shape is [1, T, 768]
        if features.dim() == 2:
            features = features.unsqueeze(0)

        return features  # [1, T, 768]

    def extract_from_file(self, audio_path: str) -> torch.Tensor:
        """
        Extract content features directly from an audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tensor of shape [1, T, 768]
        """
        import soundfile as sf

        audio, sr = sf.read(audio_path, dtype="float32")
        return self.extract(audio, sr)

    def unload(self):
        """Unload the model to free GPU memory."""
        if self._loaded:
            del self.model
            self.model = None
            self._loaded = False
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            print("[ContentExtractor] HuBERT model unloaded")
