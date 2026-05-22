"""
CorruptionEngine — applies deterministic image corruptions for robustness testing.
All corruptions are applied to PIL Images and return PIL Images.
"""
from __future__ import annotations

import math
import random
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter


SUPPORTED = ["none", "noise", "blur", "brightness", "compression", "contrast", "pixelate"]


class CorruptionEngine:
    """Apply named corruptions at a given severity [0.0 – 1.0]."""

    def apply(
        self,
        img: Image.Image,
        corruption: str,
        severity: float,
    ) -> Image.Image:
        severity = float(np.clip(severity, 0.0, 1.0))
        fn = getattr(self, f"_c_{corruption.lower()}", None)
        if fn is None or corruption == "none":
            return img
        return fn(img, severity)

    # ── Corruption implementations ────────────────────────────────────────

    def _c_noise(self, img: Image.Image, s: float) -> Image.Image:
        arr = np.array(img, dtype=np.float32)
        std = 5 + s * 80   # 5 – 85 std dev
        noise = np.random.normal(0, std, arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

    def _c_blur(self, img: Image.Image, s: float) -> Image.Image:
        radius = 0.3 + s * 4.0  # 0.3 – 4.3 px radius
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    def _c_brightness(self, img: Image.Image, s: float) -> Image.Image:
        arr = np.array(img, dtype=np.float32)
        # oscillate: low s → dark, high s → bright
        if s < 0.5:
            factor = 1.0 - s * 1.2  # down to 0.4
        else:
            factor = 1.0 + (s - 0.5) * 2.0  # up to 2.0
        return Image.fromarray(np.clip(arr * factor, 0, 255).astype(np.uint8))

    def _c_compression(self, img: Image.Image, s: float) -> Image.Image:
        """JPEG compression artefacts via re-encode."""
        import io
        quality = max(5, int(95 - s * 90))   # 95 → 5
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def _c_contrast(self, img: Image.Image, s: float) -> Image.Image:
        arr = np.array(img, dtype=np.float32)
        mean = arr.mean()
        factor = 1.0 - s * 0.85  # reduce contrast to near-grey
        return Image.fromarray(np.clip(mean + factor * (arr - mean), 0, 255).astype(np.uint8))

    def _c_pixelate(self, img: Image.Image, s: float) -> Image.Image:
        small = max(2, int(32 * (1.0 - s * 0.87)))
        return img.resize((small, small), Image.NEAREST).resize(img.size, Image.NEAREST)
