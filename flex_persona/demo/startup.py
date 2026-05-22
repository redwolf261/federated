"""
Startup orchestrator — initialises the full CIFAR-10 federated ecosystem.

Called once when the API server starts. All components are singletons stored here.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

WORKSPACE = Path(__file__).resolve().parents[3]   # project root
GENERATED = WORKSPACE / "generated_assets"
CHECKPOINTS = WORKSPACE / "checkpoints"
TRAINING_LOG = WORKSPACE / "demo" / "data" / "training_log.json"


# ── Singleton holders ─────────────────────────────────────────────────────────
_dataset: Optional[object] = None
_partition: Optional[object] = None
_inference: Optional[object] = None
_corruption: Optional[object] = None
_embedding: Optional[object] = None
_playback: Optional[object] = None
_ready = False


def is_ready() -> bool:
    return _ready


def get_dataset():
    return _dataset


def get_partition():
    return _partition


def get_inference():
    return _inference


def get_corruption():
    return _corruption


def get_embedding():
    return _embedding


def get_playback():
    return _playback


def initialise() -> None:
    """Run the full startup pipeline. Safe to call multiple times (idempotent)."""
    global _dataset, _partition, _inference, _corruption, _embedding, _playback, _ready

    if _ready:
        return

    t0 = time.perf_counter()
    logger.info("=== FL Demo Startup ===")

    # 1. Dataset
    from flex_persona.demo.dataset_manager import DatasetManager
    logger.info("[1/6] Loading CIFAR-10…")
    _dataset = DatasetManager()

    # 2. Partition
    from flex_persona.demo.partition_manager import PartitionManager
    logger.info("[2/6] Partitioning into 5 federated clients…")
    _partition = PartitionManager(_dataset)

    # 3. Generate visual assets
    logger.info("[3/6] Generating visual assets…")
    _generate_assets(_dataset, _partition)

    # 4. Inference engine
    from flex_persona.demo.inference_engine import InferenceEngine
    logger.info("[4/6] Loading model checkpoints…")
    CHECKPOINTS.mkdir(exist_ok=True)
    _inference = InferenceEngine(CHECKPOINTS)

    # 5. Corruption engine
    from flex_persona.demo.corruption_engine import CorruptionEngine
    _corruption = CorruptionEngine()
    logger.info("[5/6] Corruption engine ready")

    # 6. Embedding engine
    from flex_persona.demo.embedding_engine import EmbeddingEngine
    _embedding = EmbeddingEngine()
    # Attach backbone if models are loaded
    flex_model = _inference.get_model("flex")
    if flex_model and _inference.get_transform():
        _embedding.set_backbone(flex_model, _inference.get_transform())
    # Compute centroids from 50 images per client
    logger.info("[6/6] Computing client centroids…")
    centroid_samples = {}
    for cid in _partition.all_clients():
        idxs = _partition.gallery_for_client(cid, n=50)
        centroid_samples[cid] = [_dataset.get_image(i) for i in idxs]
    _embedding.compute_centroids_from_samples(centroid_samples)

    # Playback engine
    from flex_persona.demo.playback_engine import PlaybackEngine
    _playback = PlaybackEngine(TRAINING_LOG if TRAINING_LOG.exists() else None)

    elapsed = time.perf_counter() - t0
    _ready = True
    logger.info("=== FL Demo Ready in %.1fs ===", elapsed)


# ── Asset generation ──────────────────────────────────────────────────────────

def _generate_assets(dataset, partition) -> None:
    """Generate and cache thumbnail grids and class histograms."""
    GENERATED.mkdir(exist_ok=True)
    (GENERATED / "thumbnails").mkdir(exist_ok=True)
    (GENERATED / "histograms").mkdir(exist_ok=True)

    manifest: dict = {}

    for cid in partition.all_clients():
        gallery = partition.gallery_for_client(cid, n=20)
        saved: list[str] = []

        for i, gidx in enumerate(gallery):
            img = dataset.get_image(gidx)
            # Scale to 64×64 for display
            img_large = img.resize((64, 64), resample=0)  # NEAREST keeps pixelated CIFAR look
            fname = f"{cid}_{i:02d}_{gidx}.png"
            out = GENERATED / "thumbnails" / fname
            img_large.save(out)
            saved.append(fname)

        manifest[cid] = {
            "thumbnails": saved,
            "gallery_indices": gallery,
            "class_counts": partition.get(cid).class_counts,
        }

    with open(GENERATED / "manifest.json", "w") as f:
        json.dump(manifest, f)

    logger.info("Generated assets: %d client thumbnail sets", len(manifest))


def image_to_b64(img, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
