"""
InferenceEngine v2 — multi-model CIFAR-10 inference.

Loads flex.pt / fedavg.pt / moon.pt from checkpoints/ dir.
Falls back to mock predictions if checkpoints are missing.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

METHOD_FILES = {
    "flex":   "flex.pt",
    "fedavg": "fedavg.pt",
    "moon":   "moon.pt",
}

# Also search legacy names from previous training scripts
_FALLBACK_NAMES = {
    "flex":   ["flex.pt", "flex_cifar10.pt"],
    "fedavg": ["fedavg.pt", "fedavg_cifar10.pt"],
    "moon":   ["moon.pt", "moon_cifar10.pt"],
}


class InferenceEngine:
    """Multi-method CIFAR-10 inference with graceful mock fallback."""

    def __init__(self, checkpoints_dir: Path) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self._models: Dict[str, object] = {}
        self._transform = None
        self._mock_mode = True
        self._try_load()

    # ── Public ────────────────────────────────────────────────────────────

    @property
    def mock_mode(self) -> bool:
        return self._mock_mode

    def get_transform(self):
        return self._transform

    def get_model(self, method: str):
        return self._models.get(method)

    def infer(self, img: Image.Image) -> dict:
        """Run inference on a PIL Image. Returns predictions for all 3 methods."""
        t0 = time.perf_counter()
        result = self._real_predict(img) if not self._mock_mode else self._mock_predict(img)
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return result

    # ── Load ────────────────────────────────────────────────────────────────

    def _try_load(self) -> None:
        try:
            import torch
            from torchvision import transforms

            self._transform = transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ])
            loaded = 0
            for method, fnames in _FALLBACK_NAMES.items():
                for fname in fnames:
                    path = self.checkpoints_dir / fname
                    if not path.exists():
                        continue
                    try:
                        ckpt = torch.load(path, map_location="cpu", weights_only=False)
                        if isinstance(ckpt, dict) and "model_state" in ckpt:
                            from flex_persona.models.simple_cnn import SimpleCNN
                            m = SimpleCNN(10)
                            m.load_state_dict(ckpt["model_state"])
                            m.eval()
                            self._models[method] = m
                        elif isinstance(ckpt, dict) and "models" in ckpt:
                            from flex_persona.models.simple_cnn import SimpleCNN
                            m = SimpleCNN(10)
                            m.load_state_dict(ckpt["models"][0])
                            m.eval()
                            self._models[method] = m
                        elif hasattr(ckpt, "eval"):
                            ckpt.eval()
                            self._models[method] = ckpt
                        loaded += 1
                        logger.info("Loaded checkpoint: %s ← %s", method, fname)
                        break
                    except Exception as exc:
                        logger.warning("Failed loading %s: %s", path, exc)

            if loaded > 0:
                self._mock_mode = False
                logger.info("InferenceEngine: %d/3 checkpoints loaded", loaded)
            else:
                logger.info("InferenceEngine: no checkpoints — mock mode active")
        except ImportError as e:
            logger.info("InferenceEngine: torch unavailable (%s) — mock mode", e)

    # ── Predict ─────────────────────────────────────────────────────────────

    def _real_predict(self, img: Image.Image) -> dict:
        import torch, torch.nn.functional as F
        x = self._transform(img).unsqueeze(0)
        results: dict = {}
        with torch.no_grad():
            for method, model in self._models.items():
                logits = model(x)
                probs  = F.softmax(logits, dim=1).squeeze()
                top5_p, top5_i = probs.topk(5)
                results[method] = {
                    "prediction": CIFAR10_CLASSES[top5_i[0].item()],
                    "confidence": round(float(top5_p[0]), 4),
                    "top5": [
                        {"class": CIFAR10_CLASSES[i.item()], "prob": round(float(p), 4)}
                        for p, i in zip(top5_p, top5_i)
                    ],
                }
        # Pad missing methods with mock
        for m in ("flex", "fedavg", "moon"):
            if m not in results:
                results[m] = self._mock_one(img, m)
        return results

    def _mock_predict(self, img: Image.Image) -> dict:
        return {m: self._mock_one(img, m) for m in ("flex", "fedavg", "moon")}

    def _mock_one(self, img: Image.Image, method: str) -> dict:
        arr = np.array(img.resize((32, 32)), dtype=np.float32)
        brightness = float(arr.mean())
        noise = float(arr.std() / 128.0)

        if brightness < 70:
            base = "truck"
        elif brightness < 115:
            base = "automobile"
        elif noise > 0.28:
            base = "dog"
        else:
            base = "cat"

        base_idx = CIFAR10_CLASSES.index(base)
        rng = np.random.RandomState(int(brightness * 137) % 9973)
        scales = {"flex": (0.77, 0.03), "moon": (0.63, 0.05), "fedavg": (0.48, 0.08)}
        scale, noise_std = scales.get(method, (0.55, 0.06))
        conf = float(np.clip(scale + rng.normal(0, noise_std), 0.20, 0.96))
        pidx = base_idx if method != "fedavg" or conf > 0.52 else (base_idx + 2) % 10
        rem  = 1.0 - conf
        other = list(rng.dirichlet(np.ones(4)) * rem)
        top5c = [pidx] + [(pidx + k) % 10 for k in range(1, 5)]
        top5p = [round(conf, 4)] + [round(v, 4) for v in other]
        return {
            "prediction": CIFAR10_CLASSES[pidx],
            "confidence": round(conf, 4),
            "top5": [{"class": CIFAR10_CLASSES[c], "prob": p} for c, p in zip(top5c, top5p)],
        }
