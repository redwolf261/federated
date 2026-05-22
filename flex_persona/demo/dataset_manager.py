"""
DatasetManager — loads CIFAR-10 from raw python batches (no torchvision dependency).
Provides fast O(1) image lookup by global index (0-49999 train, 50000-59999 test).
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# Canonical CIFAR-10 raw batch directory relative to workspace
_DEFAULT_BATCH_DIR = Path(__file__).resolve().parents[3] / "cifar-10-python" / "cifar-10-batches-py"


class DatasetManager:
    """
    Loads all CIFAR-10 batches into RAM at construction time.
    Provides image lookup by global index without torchvision.
    """

    def __init__(self, batch_dir: Optional[Path] = None) -> None:
        self.batch_dir = Path(batch_dir) if batch_dir else _DEFAULT_BATCH_DIR
        self._images: np.ndarray  # (N, 32, 32, 3) uint8
        self._labels: np.ndarray  # (N,) int
        self._train_size: int = 0
        self._loaded = False
        self._load()

    # ── Public API ──────────────────────────────────────────────────────────

    @property
    def train_size(self) -> int:
        return self._train_size

    @property
    def total_size(self) -> int:
        return len(self._images)

    def get_image(self, idx: int) -> Image.Image:
        """Return PIL Image for global index (train 0-49999, test 50000-59999)."""
        arr = self._images[idx]  # (32,32,3) uint8
        return Image.fromarray(arr)

    def get_label(self, idx: int) -> int:
        return int(self._labels[idx])

    def get_class_name(self, idx: int) -> str:
        return CIFAR10_CLASSES[self.get_label(idx)]

    def get_indices_by_class(self, class_idx: int, split: str = "train") -> List[int]:
        """Return all global indices of a class in the specified split."""
        if split == "train":
            rng = range(self._train_size)
        elif split == "test":
            rng = range(self._train_size, self.total_size)
        else:
            rng = range(self.total_size)
        return [i for i in rng if self._labels[i] == class_idx]

    def sample_class_indices(
        self, class_idx: int, n: int, split: str = "train", seed: int = 42
    ) -> List[int]:
        idxs = self.get_indices_by_class(class_idx, split)
        rng = np.random.default_rng(seed)
        return rng.choice(idxs, size=min(n, len(idxs)), replace=False).tolist()

    def class_counts(self, indices: List[int]) -> Dict[str, int]:
        counts: Dict[str, int] = {c: 0 for c in CIFAR10_CLASSES}
        for i in indices:
            counts[CIFAR10_CLASSES[self._labels[i]]] += 1
        return counts

    # ── Internal ─────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self.batch_dir.exists():
            raise FileNotFoundError(
                f"CIFAR-10 batch dir not found: {self.batch_dir}\n"
                "Download cifar-10-python.tar.gz from https://www.cs.toronto.edu/~kriz/cifar.html"
            )

        all_imgs: list[np.ndarray] = []
        all_lbls: list[int] = []

        # Load 5 training batches in order
        for i in range(1, 6):
            p = self.batch_dir / f"data_batch_{i}"
            imgs, lbls = self._read_batch(p)
            all_imgs.append(imgs)
            all_lbls.extend(lbls)

        self._train_size = sum(len(b) for b in all_imgs)

        # Load test batch
        t_imgs, t_lbls = self._read_batch(self.batch_dir / "test_batch")
        all_imgs.append(t_imgs)
        all_lbls.extend(t_lbls)

        self._images = np.concatenate(all_imgs, axis=0)
        self._labels = np.array(all_lbls, dtype=np.int32)
        self._loaded = True
        logger.info(
            "DatasetManager: loaded %d train + %d test CIFAR-10 images",
            self._train_size,
            len(t_lbls),
        )

    @staticmethod
    def _read_batch(path: Path) -> Tuple[np.ndarray, List[int]]:
        with open(path, "rb") as f:
            d = pickle.load(f, encoding="latin1")
        imgs = d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # (N,32,32,3)
        lbls: List[int] = d["labels"]
        return imgs.astype(np.uint8), lbls
