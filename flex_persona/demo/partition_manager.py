"""
PartitionManager — partitions CIFAR-10 into 5 heterogeneous federated clients.

Client distributions (fixed, deterministic):
    A → cats (3), dogs (5)           — domestic animals
    B → trucks (9), ships (8)        — large vehicles
    C → birds (2), frogs (6)         — small animals / wildlife
    D → automobiles (1), airplanes (0) — transport machines
    E → mixed all classes + corrupted  — OOD / evaluation client
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .dataset_manager import DatasetManager, CIFAR10_CLASSES

logger = logging.getLogger(__name__)

# ── Client spec ──────────────────────────────────────────────────────────────
@dataclass
class ClientSpec:
    id: str
    label: str
    description: str
    color: str
    primary_classes: List[int]   # class indices this client owns heavily
    samples_per_class: int = 800  # training samples per primary class
    minority_per_class: int = 40  # small noise from other classes
    is_ood: bool = False          # OOD / evaluation-only flag


CLIENT_SPECS: Dict[str, ClientSpec] = {
    "A": ClientSpec("A", "Domestic Animals", "Cats & Dogs",       "#22d39a", [3, 5]),
    "B": ClientSpec("B", "Large Vehicles",   "Trucks & Ships",    "#3b9eff", [9, 8]),
    "C": ClientSpec("C", "Wildlife",         "Birds & Frogs",     "#ff8c42", [2, 6]),
    "D": ClientSpec("D", "Transport",        "Automobiles & Planes", "#fbbf24", [1, 0]),
    "E": ClientSpec("E", "OOD / Mixed",      "All classes + corrupted", "#a78bfa",
                    [0,1,2,3,4,5,6,7,8,9], samples_per_class=120, is_ood=True),
}


@dataclass
class ClientPartition:
    spec: ClientSpec
    train_indices: List[int]          # global indices into CIFAR-10 train set
    eval_indices: List[int]           # a held-out eval slice
    class_counts: Dict[str, int] = field(default_factory=dict)
    gallery_indices: List[int] = field(default_factory=list)  # 20 thumbnails per client


class PartitionManager:
    """Deterministic heterogeneous partition of CIFAR-10."""

    def __init__(self, dataset: DatasetManager, seed: int = 42) -> None:
        self.dataset = dataset
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.partitions: Dict[str, ClientPartition] = {}
        self._build()

    # ── Public ──────────────────────────────────────────────────────────────

    def get(self, client_id: str) -> ClientPartition:
        return self.partitions[client_id]

    def all_clients(self) -> List[str]:
        return list(self.partitions.keys())

    def gallery_for_client(self, client_id: str, n: int = 20) -> List[int]:
        """Return n representative train indices for gallery display."""
        p = self.partitions[client_id]
        if len(p.gallery_indices) >= n:
            return p.gallery_indices[:n]
        return p.train_indices[:n]

    def to_dict(self) -> dict:
        """Serialisable summary (no numpy)."""
        out = {}
        for cid, part in self.partitions.items():
            out[cid] = {
                "label": part.spec.label,
                "description": part.spec.description,
                "color": part.spec.color,
                "primary_classes": [CIFAR10_CLASSES[i] for i in part.spec.primary_classes],
                "train_count": len(part.train_indices),
                "eval_count": len(part.eval_indices),
                "class_counts": part.class_counts,
                "gallery_indices": part.gallery_indices,
                "is_ood": part.spec.is_ood,
            }
        return out

    # ── Internal ─────────────────────────────────────────────────────────────

    def _build(self) -> None:
        ds = self.dataset
        # Pool of all train indices grouped by class
        class_pools: Dict[int, List[int]] = {
            c: ds.get_indices_by_class(c, "train") for c in range(10)
        }

        # Shuffle each pool deterministically
        for c in class_pools:
            self._rng.shuffle(class_pools[c])

        # Track how many indices each class has already assigned
        class_cursor: Dict[int, int] = {c: 0 for c in range(10)}

        for cid, spec in CLIENT_SPECS.items():
            train_idxs: List[int] = []

            # Primary classes — large allocation
            for cls in spec.primary_classes:
                n = spec.samples_per_class
                pool = class_pools[cls]
                start = class_cursor[cls]
                chunk = pool[start: start + n]
                train_idxs.extend(chunk)
                class_cursor[cls] = start + len(chunk)

            # Minority contamination from other classes
            if not spec.is_ood:
                minority_classes = [c for c in range(10) if c not in spec.primary_classes]
                for cls in minority_classes:
                    n = spec.minority_per_class
                    pool = class_pools[cls]
                    start = class_cursor[cls]
                    chunk = pool[start: start + n]
                    train_idxs.extend(chunk)
                    class_cursor[cls] = start + len(chunk)

            # Shuffle the combined indices
            train_arr = np.array(train_idxs)
            self._rng.shuffle(train_arr)
            train_idxs = train_arr.tolist()

            # Hold-out 10% for eval
            split = max(1, len(train_idxs) // 10)
            eval_idxs = train_idxs[-split:]
            train_idxs = train_idxs[:-split]

            # Gallery: 20 evenly-spaced indices covering primary classes
            gallery: List[int] = []
            per_class = 4 if not spec.is_ood else 2
            for cls in (spec.primary_classes if not spec.is_ood else list(range(10))):
                class_in_train = [i for i in train_idxs if ds.get_label(i) == cls]
                step = max(1, len(class_in_train) // per_class)
                gallery.extend(class_in_train[::step][:per_class])

            partition = ClientPartition(
                spec=spec,
                train_indices=train_idxs,
                eval_indices=eval_idxs,
                class_counts=ds.class_counts(train_idxs),
                gallery_indices=gallery[:20],
            )
            self.partitions[cid] = partition
            logger.info(
                "Client %s: %d train, %d eval, primary=%s",
                cid, len(train_idxs), len(eval_idxs),
                [CIFAR10_CLASSES[c] for c in spec.primary_classes],
            )
