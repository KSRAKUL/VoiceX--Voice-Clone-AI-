"""
Voice X AI — RVC Inference Pipeline

Converts source voice audio into the target voice using a fine-tuned
RVC v2 model. This is the core voice conversion operation:

1. Extract content features (HuBERT) from source → captures *what* is said
2. Extract pitch contour (RMVPE) from source → captures *how* it's said
3. Retrieve nearest target features via FAISS → closest timbre match
4. Blend source content with target timbre features
5. Feed [blended features + source pitch] into RVC generator
6. Generator outputs converted waveform at 40kHz

The source's words, rhythm, and emotion are preserved — only the voice
timbre/identity changes.
"""

import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
from pathlib import Path
from typing import Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings
from core.content_extractor import ContentExtractor
from core.pitch_extractor import PitchExtractor
from core.rvc_model import SynthesizerTrnMs768NSFsid
from core.faiss_index import FAISSIndex, load_index_for_target
from core.postprocess import postprocess_audio


class VoiceConverter:
    """
    Main voice conversion engine.
    
    Holds loaded models and performs inference. Designed to be
    initialized once and reused for multiple conversions with the
    same target voice.
    """

    def __init__(self, device: Optional[str] = None):
        self.device = torch.device(device or settings.device)
        self.content_extractor = ContentExtractor(device=str(self.device))
        self.pitch_extractor = PitchExtractor(device=str(self.device))

        # These are set per target voice
        self.net_g: Optional[SynthesizerTrnMs768NSFsid] = None
        self.faiss_index: Optional[FAISSIndex] = None
        self.target_features: Optional[np.ndarray] = None
        self.current_target_id: Optional[str] = None

    def load_extractors(self):
        """Load HuBERT and RMVPE models."""
        self.content_extractor.load()
        self.pitch_extractor.load()

    def load_target(self, target_id: str):
        """
        Load a fine-tuned model and FAISS index for a target voice.
        
        Args:
            target_id: The target voice ID to load
        """
        if self.current_target_id == target_id and self.net_g is not None:
            return  # Already loaded

        model_path = Path(settings.models_dir) / f"{target_id}.pth"
        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained model found for target '{target_id}'. "
                f"Train the target voice first via /api/train/{target_id}"
            )

        print(f"[VoiceConverter] Loading target model: {target_id}")

        # Load the generator model
        self.net_g = SynthesizerTrnMs768NSFsid(sr=settings.sample_rate).to(self.device)

        checkpoint = torch.load(str(model_path), map_location=self.device, weights_only=False)
        if "model" in checkpoint:
            self.net_g.load_state_dict(checkpoint["model"], strict=False)
        else:
            self.net_g.load_state_dict(checkpoint, strict=False)

        self.net_g.eval()

        # Load FAISS index
        self.faiss_index, self.target_features = load_index_for_target(target_id)
        self.current_target_id = target_id

        print(f"[VoiceConverter] Target loaded: {target_id} "
              f"(index: {self.faiss_index.num_vectors} vectors)")

    def convert(
        self,
        source_audio: np.ndarray,
        source_sr: int = None,
        target_id: str = None,
        index_rate: float = None,
        pitch_shift: int = None,
        noise_scale: float = 0.667,
    ) -> np.ndarray:
        """
        Convert source audio to the target voice.
        
        Args:
            source_audio: Source audio as float32 numpy array
            source_sr: Source sample rate (default: settings.sample_rate)
            target_id: Target voice ID (loads model if different from current)
            index_rate: FAISS retrieval blend ratio (0.0-1.0, default 0.75)
            pitch_shift: Pitch shift in semitones (0 = no shift)
            noise_scale: Stochastic noise scale (lower = more deterministic)
            
        Returns:
            Converted audio as float32 numpy array at 40kHz
        """
        if source_sr is None:
            source_sr = settings.sample_rate
        if index_rate is None:
            index_rate = settings.default_index_rate
        if pitch_shift is None:
            pitch_shift = settings.default_pitch_shift

        # Load target model if needed
        if target_id is not None:
            self.load_target(target_id)

        if self.net_g is None:
            raise ValueError("No target model loaded. Call load_target() first.")

        # Ensure extractors are loaded
        if not self.content_extractor._loaded:
            self.content_extractor.load()
        if not self.pitch_extractor._loaded:
            self.pitch_extractor.load()

        print(f"[VoiceConverter] Converting audio ({len(source_audio)/source_sr:.1f}s) "
              f"→ target: {self.current_target_id}")

        # --- Step 1: Extract content features (originally 50 Hz) ---
        phone = self.content_extractor.extract(source_audio, source_sr)  # [1, T, 768]
        # Upsample content features to 100 Hz using linear interpolation
        phone = F.interpolate(
            phone.permute(0, 2, 1),
            scale_factor=2.0,
            mode="linear",
            align_corners=False,
        ).permute(0, 2, 1)
        phone_np = phone.squeeze(0).cpu().numpy()  # [T_upsampled, 768]

        # --- Step 2: Extract pitch (extracted by RMVPE at 100 Hz) ---
        f0 = self.pitch_extractor.extract(source_audio, source_sr)  # [T_pitch]

        # Apply pitch shift if requested
        if pitch_shift != 0:
            f0 = self._apply_pitch_shift(f0, pitch_shift)

        # Align F0 to the upsampled content feature time steps
        t_phone = phone_np.shape[0]
        if len(f0) > t_phone:
            f0 = f0[:t_phone]
        elif len(f0) < t_phone:
            f0 = np.pad(f0, (0, t_phone - len(f0)))

        # Convert to coarse pitch
        f0_coarse = self.pitch_extractor.f0_to_coarse(f0)

        # --- Step 3: FAISS retrieval and blending ---
        if self.faiss_index is not None and index_rate > 0:
            phone_blended = self.faiss_index.retrieve_and_blend(
                phone_np,
                self.target_features,
                index_rate=index_rate,
            )
        else:
            phone_blended = phone_np

        # --- Step 4: Run through generator ---
        with torch.no_grad():
            phone_tensor = torch.from_numpy(phone_blended).float().unsqueeze(0).to(self.device)
            phone_lengths = torch.LongTensor([t_phone]).to(self.device)
            pitch_tensor = torch.from_numpy(f0_coarse).long().unsqueeze(0).to(self.device)
            pitchf_tensor = torch.from_numpy(f0).float().unsqueeze(0).to(self.device)
            speaker_id = torch.LongTensor([0]).to(self.device)

            audio_output, _, _ = self.net_g.infer(
                phone_tensor,
                phone_lengths,
                pitch_tensor,
                pitchf_tensor,
                speaker_id,
                noise_scale=noise_scale,
            )

        # Convert to numpy
        converted = audio_output.squeeze().cpu().numpy()

        print(f"[VoiceConverter] Conversion complete: {len(converted)/settings.sample_rate:.1f}s output")

        return converted

    def convert_file(
        self,
        source_path: str,
        target_id: str,
        output_path: str = None,
        index_rate: float = None,
        pitch_shift: int = None,
        apply_postprocessing: bool = True,
    ) -> str:
        """
        Convert a source audio file to the target voice and save the result.
        
        Args:
            source_path: Path to source audio file
            target_id: Target voice ID
            output_path: Where to save output (auto-generated if None)
            index_rate: FAISS blend ratio
            pitch_shift: Pitch shift in semitones
            apply_postprocessing: Whether to run post-processing pipeline
            
        Returns:
            Path to the converted audio file
        """
        # Load source audio
        source_audio, sr = sf.read(source_path, dtype="float32")

        # Convert
        converted = self.convert(
            source_audio, sr, target_id,
            index_rate=index_rate,
            pitch_shift=pitch_shift,
        )

        # Post-process
        if apply_postprocessing:
            converted = postprocess_audio(converted, settings.sample_rate)

        # Save
        if output_path is None:
            output_dir = settings.outputs_dir
            output_dir.mkdir(parents=True, exist_ok=True)
            import uuid
            output_path = str(output_dir / f"converted_{uuid.uuid4().hex[:8]}.wav")

        sf.write(output_path, converted, settings.sample_rate, subtype="FLOAT")

        print(f"[VoiceConverter] Saved: {output_path}")
        return output_path

    @staticmethod
    def _apply_pitch_shift(f0: np.ndarray, semitones: int) -> np.ndarray:
        """
        Shift the F0 contour by the given number of semitones.
        
        Positive = higher pitch, Negative = lower pitch.
        Only affects voiced frames (F0 > 0).
        """
        factor = 2 ** (semitones / 12.0)
        shifted = f0.copy()
        voiced = shifted > 0
        shifted[voiced] *= factor
        return shifted

    def unload(self):
        """Unload all models to free memory."""
        self.content_extractor.unload()
        self.pitch_extractor.unload()
        if self.net_g is not None:
            del self.net_g
            self.net_g = None
        if self.faiss_index is not None:
            del self.faiss_index
            self.faiss_index = None
        self.current_target_id = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        print("[VoiceConverter] All models unloaded")


# Module-level singleton for the API to use
_converter: Optional[VoiceConverter] = None


def get_converter() -> VoiceConverter:
    """Get or create the global VoiceConverter instance."""
    global _converter
    if _converter is None:
        _converter = VoiceConverter()
    return _converter
