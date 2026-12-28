"""Zero-shot voice conversion: no training, just a short sample of the target voice."""

import logging
import threading

import numpy as np
import torch
from torch.nn.utils import parametrize

from config import settings
from core.audio.effects import trim_silence
from core.openvoice.network import HOP_LENGTH, SAMPLE_RATE, ToneConverter

log = logging.getLogger("voicex.converter")

# Long audio is converted in segments to bound memory use. Each segment gets context on
# both sides, which is cut off again so that the joins are inaudible.
MAX_SEGMENT = 20 * SAMPLE_RATE
CUT_SEARCH = 4 * SAMPLE_RATE
CONTEXT = SAMPLE_RATE // 2


class ModelMissingError(RuntimeError):
    def __init__(self):
        super().__init__(
            "The voice model is not downloaded yet. Run: python scripts/download_models.py"
        )


class VoiceConverter:
    """Loads the network on first use and keeps it in memory."""

    def __init__(self):
        self.device = torch.device(settings.device)
        self._network: ToneConverter | None = None
        self._lock = threading.Lock()

    def load(self) -> ToneConverter:
        with self._lock:
            if self._network is None:
                if not settings.model_path.exists():
                    raise ModelMissingError
                state = torch.load(settings.model_path, map_location="cpu", weights_only=True)
                network = ToneConverter()
                network.load_state_dict(state["model"])
                _remove_weight_norm(network)
                self._network = network.to(self.device).eval()
                log.info("Voice model loaded on %s", self.device)
            return self._network

    @torch.inference_mode()
    def embed(self, audio: np.ndarray) -> np.ndarray:
        """Summarize the voice in a recording as a 256-dim embedding."""
        speech = trim_silence(audio)[:int(settings.max_reference_sec * SAMPLE_RATE)]
        return self.load().embed(self._batch(speech))[0, :, 0].cpu().numpy()

    @torch.inference_mode()
    def convert(self, audio: np.ndarray, target: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """Say `audio` in the target voice, keeping its length and timing.

        `strength` runs from 0 (the original voice) to 1 (the target voice).
        """
        network = self.load()
        source = self.embed(audio)
        blend = source + (target - source) * strength
        voices = [torch.from_numpy(v).to(self.device).view(1, -1, 1) for v in (source, blend)]

        padded = np.pad(audio, CONTEXT, mode="reflect")
        cuts = find_cuts(audio)
        pieces = []
        for start, end in zip(cuts, cuts[1:]):
            segment = padded[start:end + 2 * CONTEXT]
            # The network works in whole hops, so complete the last one.
            segment = np.pad(segment, (0, -len(segment) % HOP_LENGTH))
            output = network.convert(self._batch(segment), *voices)[0].cpu().numpy()
            pieces.append(output[CONTEXT:CONTEXT + end - start])
        return np.concatenate(pieces)

    def _batch(self, audio: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(audio).to(self.device).unsqueeze(0)


def find_cuts(audio: np.ndarray) -> list[int]:
    """Segment boundaries, including both ends, placed at the quietest nearby moment."""
    frame = SAMPLE_RATE // 20
    cuts = [0]
    while len(audio) - cuts[-1] > MAX_SEGMENT:
        begin = cuts[-1] + MAX_SEGMENT - CUT_SEARCH
        window = audio[begin:begin + CUT_SEARCH]
        energy = (window[:len(window) // frame * frame].reshape(-1, frame) ** 2).mean(axis=1)
        cuts.append(begin + int(energy.argmin()) * frame + frame // 2)
    return [*cuts, len(audio)]


def _remove_weight_norm(network: torch.nn.Module) -> None:
    """Bake the normalized weights in. Only training needs them separate."""
    for module in list(network.modules()):
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight")


converter = VoiceConverter()
