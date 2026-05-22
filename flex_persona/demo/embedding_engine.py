"""
EmbeddingEngine — computes feature embeddings and nearest-client matching.

Uses the loaded FLEX model as backbone (or falls back to flattened pixel features).
Pre-computes client centroids from a sample of each client's training images.
Nearest-client is determined by cosine similarity of the query embedding to centroids.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


class EmbeddingEngine:
    """
    Embedding-based nearest-client matching.

    Two-stage fallback:
        1. Use model feature backbone if available.
        2. Fall back to normalised pixel histogram features.
    """

    def __init__(self) -> None:
        self._model = None          # will be set by startup
        self._transform = None
        self._centroids: Dict[str, np.ndarray] = {}  # client_id → centroid vector
        self._centroid_counts: Dict[str, int] = {}

    # ── Setup ────────────────────────────────────────────────────────────────

    def set_backbone(self, model, transform) -> None:
        """Attach a pretrained model to use as feature extractor."""
        self._model = model
        self._transform = transform
        logger.info("EmbeddingEngine: backbone attached")

    def set_centroids(self, centroids: Dict[str, np.ndarray]) -> None:
        """Provide precomputed centroids (client_id → 1-D array)."""
        self._centroids = {k: self._normalise(v) for k, v in centroids.items()}
        logger.info("EmbeddingEngine: %d centroids loaded", len(self._centroids))

    def compute_centroids_from_samples(
        self,
        client_samples: Dict[str, List[Image.Image]],
    ) -> None:
        """Compute and store centroids from lists of PIL images per client."""
        for cid, imgs in client_samples.items():
            vecs = [self._embed_one(img) for img in imgs]
            if vecs:
                self._centroids[cid] = self._normalise(np.mean(vecs, axis=0))
                self._centroid_counts[cid] = len(vecs)
        logger.info(
            "EmbeddingEngine: centroids computed from samples — %s",
            {k: v for k, v in self._centroid_counts.items()},
        )

    # ── Query ─────────────────────────────────────────────────────────────────

    def nearest_client(
        self, img: Image.Image
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Returns (nearest_client_id, cosine_similarity, all_scores).
        all_scores is a dict of client_id → cosine similarity [0,1].
        """
        if not self._centroids:
            # fallback — return E (OOD) with low confidence
            return "E", 0.40, {c: 0.20 for c in "ABCDE"}

        q = self._normalise(self._embed_one(img))
        scores: Dict[str, float] = {}
        for cid, centroid in self._centroids.items():
            sim = float(np.dot(q, centroid))          # cosine (both normalised)
            scores[cid] = round(max(0.0, sim), 4)

        best = max(scores, key=lambda k: scores[k])
        return best, scores[best], scores

    # ── Internal ─────────────────────────────────────────────────────────────

    def _embed_one(self, img: Image.Image) -> np.ndarray:
        if self._model is not None and self._transform is not None:
            return self._model_embed(img)
        return self._pixel_embed(img)

    def _model_embed(self, img: Image.Image) -> np.ndarray:
        """Extract penultimate-layer features from the backbone model."""
        try:
            import torch
            with torch.no_grad():
                x = self._transform(img).unsqueeze(0)
                # Try to get features before final FC layer
                if hasattr(self._model, 'features'):
                    feat = self._model.features(x).flatten().cpu().numpy()
                elif hasattr(self._model, 'forward_features'):
                    feat = self._model.forward_features(x).flatten().cpu().numpy()
                else:
                    # Generic: run forward, catch intermediate output via hook
                    features = {}
                    def hook(m, inp, out):
                        features['f'] = out.detach().flatten().cpu().numpy()
                    # Register hook on second-to-last layer
                    layers = list(self._model.children())
                    if len(layers) >= 2:
                        h = layers[-2].register_forward_hook(hook)
                        self._model(x)
                        h.remove()
                        feat = features.get('f', self._pixel_embed(img))
                    else:
                        feat = self._pixel_embed(img)
            return feat
        except Exception as e:
            logger.debug("model_embed failed: %s", e)
            return self._pixel_embed(img)

    def _pixel_embed(self, img: Image.Image) -> np.ndarray:
        """64-bin per-channel colour histogram as fallback feature."""
        arr = np.array(img.resize((32, 32)), dtype=np.float32) / 255.0
        bins = 16
        hist = []
        for c in range(3):
            h, _ = np.histogram(arr[:, :, c], bins=bins, range=(0.0, 1.0))
            hist.append(h.astype(np.float32))
        return np.concatenate(hist)  # 48-d

    @staticmethod
    def _normalise(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / (n + 1e-8)
