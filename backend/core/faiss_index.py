"""
Voice X AI — FAISS Retrieval Index

Manages the FAISS (Facebook AI Similarity Search) index for target voice
feature retrieval. This is what gives RVC its quality advantage over
zero-shot methods:

Instead of generating an approximation of the target voice, the model
looks up the closest real feature vectors from the actual target audio
at inference time. This produces much more accurate timbre matching.

Index operations:
- Build: Extract HuBERT features from all target chunks → train IVF index
- Save/Load: Persist index per target voice ID
- Query: Find nearest target features for source features
- Blend: Mix retrieved features with source features (index_rate parameter)
"""

import numpy as np
import faiss
from pathlib import Path
from typing import Optional

try:
    from config import settings
except ImportError:
    from backend.config import settings


class FAISSIndex:
    """
    FAISS index for target voice feature retrieval.
    
    Uses IVF-Flat (Inverted File with Flat storage) for efficient
    nearest-neighbor search in the 768-dimensional feature space.
    """

    FEATURE_DIM = 768  # HuBERT v2 feature dimension

    def __init__(self):
        self.index = None
        self.is_trained = False

    def build(self, features: np.ndarray, n_clusters: int = None) -> "FAISSIndex":
        """
        Build a FAISS index from target voice features.
        
        Args:
            features: Feature matrix [N, 768] from target voice chunks
            n_clusters: Number of IVF clusters (auto-determined if None)
            
        Returns:
            self for chaining
        """
        features = features.astype(np.float32)
        n_samples = features.shape[0]

        if n_clusters is None:
            # Rule of thumb: sqrt(N) clusters, clamped to reasonable range
            n_clusters = max(1, min(int(np.sqrt(n_samples)), 256))

        if n_samples < n_clusters:
            # Too few samples for IVF — use flat index
            self.index = faiss.IndexFlatL2(self.FEATURE_DIM)
            self.index.add(features)
        else:
            # IVF-Flat index for efficient search
            quantizer = faiss.IndexFlatL2(self.FEATURE_DIM)
            self.index = faiss.IndexIVFFlat(
                quantizer,
                self.FEATURE_DIM,
                n_clusters,
                faiss.METRIC_L2,
            )

            # Train the index on the feature set
            self.index.train(features)
            self.index.add(features)

            # Set nprobe for search quality/speed tradeoff
            self.index.nprobe = min(n_clusters, 16)

        self.is_trained = True
        print(f"[FAISSIndex] Built index with {n_samples} vectors, {n_clusters} clusters")

        return self

    def save(self, path: str) -> None:
        """Save the FAISS index to disk."""
        if self.index is None:
            raise ValueError("No index to save — call build() first")

        path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, path)
        print(f"[FAISSIndex] Saved index to {path}")

    def load(self, path: str) -> "FAISSIndex":
        """Load a FAISS index from disk."""
        path = str(path)
        if not Path(path).exists():
            raise FileNotFoundError(f"FAISS index not found: {path}")

        self.index = faiss.read_index(path)
        self.is_trained = True
        print(f"[FAISSIndex] Loaded index from {path} ({self.index.ntotal} vectors)")

        return self

    def search(self, query_features: np.ndarray, top_k: int = 1) -> tuple:
        """
        Search for nearest neighbors in the index.
        
        Args:
            query_features: Query feature matrix [N, 768]
            top_k: Number of nearest neighbors to return
            
        Returns:
            Tuple of (distances, indices) each of shape [N, top_k]
        """
        if self.index is None:
            raise ValueError("No index loaded — call build() or load() first")

        query_features = query_features.astype(np.float32)
        distances, indices = self.index.search(query_features, top_k)

        return distances, indices

    def retrieve_and_blend(
        self,
        source_features: np.ndarray,
        stored_features: np.ndarray,
        index_rate: float = None,
    ) -> np.ndarray:
        """
        Retrieve nearest target features and blend with source features.
        
        This is the key operation in RVC inference:
        1. For each source feature vector, find the closest target feature
        2. Blend the retrieved target feature with the source feature
        
        The index_rate controls how much target timbre vs source content
        is preserved:
        - 0.0 = pure source (no voice conversion effect)
        - 1.0 = pure retrieved target (maximum voice conversion)
        - 0.75 = default blend (good balance of quality and naturalness)
        
        Args:
            source_features: Source HuBERT features [N, 768]
            stored_features: All target features used to build the index [M, 768]
            index_rate: Blend ratio (0.0 to 1.0)
            
        Returns:
            Blended features [N, 768]
        """
        if index_rate is None:
            index_rate = settings.default_index_rate

        if index_rate == 0.0 or self.index is None:
            return source_features

        source_features = source_features.astype(np.float32)
        stored_features = stored_features.astype(np.float32)

        # Find nearest neighbors
        _, indices = self.search(source_features, top_k=1)

        # Retrieve the corresponding target features
        retrieved = stored_features[indices.squeeze(1)]  # [N, 768]

        # Blend: linear interpolation
        blended = (1 - index_rate) * source_features + index_rate * retrieved

        return blended.astype(np.float32)

    @property
    def num_vectors(self) -> int:
        """Number of vectors in the index."""
        if self.index is None:
            return 0
        return self.index.ntotal


def build_index_for_target(
    target_id: str,
    features: np.ndarray,
) -> tuple:
    """
    Build and save a FAISS index for a target voice.
    
    Args:
        target_id: Target voice identifier
        features: Feature matrix [N, 768] from all target voice chunks
        
    Returns:
        Tuple of (FAISSIndex, index_path, features_path)
    """
    models_dir = Path(settings.models_dir)
    index_path = models_dir / f"{target_id}.index"
    features_path = models_dir / f"{target_id}_features.npy"

    # Save raw features for later retrieval during inference
    np.save(str(features_path), features)

    # Build and save index
    idx = FAISSIndex()
    idx.build(features)
    idx.save(str(index_path))

    return idx, index_path, features_path


def load_index_for_target(target_id: str) -> tuple:
    """
    Load a previously built FAISS index and features for a target voice.
    
    Args:
        target_id: Target voice identifier
        
    Returns:
        Tuple of (FAISSIndex, features_array)
    """
    models_dir = Path(settings.models_dir)
    index_path = models_dir / f"{target_id}.index"
    features_path = models_dir / f"{target_id}_features.npy"

    idx = FAISSIndex()
    idx.load(str(index_path))

    features = np.load(str(features_path))

    return idx, features
