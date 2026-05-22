"""Rule-based distribution matcher for FL demo.

Maps image characteristics to client personas based on visual features
and prediction confidence patterns. Deterministic, fast, and explainable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
]

ANIMAL_CLASSES   = {'cat', 'dog', 'deer', 'horse'}
VEHICLE_CLASSES  = {'truck', 'automobile', 'ship', 'airplane'}
UNSEEN_CLASSES   = {'bird', 'frog', 'ship'}   # Client E specialty


@dataclass
class ImageStats:
    blur_score: float           # Laplacian variance normalized 0-1 (low = blurry)
    brightness: float           # Mean pixel value 0-255
    noise_level: float          # Pixel std normalized 0-1 (high = noisy)
    dominant_prediction: str
    top_confidence: float
    prediction_entropy: float   # Higher = more uncertain


@dataclass
class MatchResult:
    nearest_client: str
    match_confidence: float
    dominant_classes: list[str]
    corruption_detected: Optional[str]
    corruption_intensity: float
    contributing_clients: list[str]
    explanation: str
    robustness_scores: dict[str, int]   # flex, fedavg, moon: 0-100


class DistributionMatcher:
    """Maps image features to client distribution profiles using deterministic rules."""

    def match(self, stats: ImageStats, predictions: dict) -> MatchResult:
        """Run rule-based matching. Returns MatchResult."""
        corruption = self._detect_corruption(stats)
        nearest, conf, explanation = self._match_client(stats, predictions, corruption)
        contributing = self._get_contributing(stats, nearest, corruption)
        robustness   = self._compute_robustness(predictions, corruption)
        dominant     = self._get_dominant_classes(predictions)

        return MatchResult(
            nearest_client=nearest,
            match_confidence=round(conf, 2),
            dominant_classes=dominant,
            corruption_detected=corruption[0] if corruption else None,
            corruption_intensity=round(corruption[1], 2) if corruption else 0.0,
            contributing_clients=contributing,
            explanation=explanation,
            robustness_scores=robustness,
        )

    # ── Internal helpers ────────────────────────────────────────────────────

    def _detect_corruption(
        self, stats: ImageStats
    ) -> Optional[tuple[str, float]]:
        if stats.noise_level > 0.18:
            return ('noise', min(stats.noise_level / 0.35, 1.0))
        if stats.blur_score < 0.15:
            return ('blur', 1.0 - stats.blur_score / 0.15)
        if stats.brightness > 210 or stats.brightness < 35:
            intensity = max(
                (stats.brightness - 210) / 45.0,
                (35.0 - stats.brightness) / 35.0,
            )
            return ('brightness', min(abs(intensity), 1.0))
        return None

    def _match_client(
        self,
        stats: ImageStats,
        predictions: dict,
        corruption: Optional[tuple[str, float]],
    ) -> tuple[str, float, str]:
        pred = stats.dominant_prediction.lower()
        conf = stats.top_confidence

        if pred in VEHICLE_CLASSES and conf > 0.35:
            return ('B', conf * 0.92,
                    f"'{pred}' matches Client B's vehicle-heavy distribution")

        if pred in ANIMAL_CLASSES and conf > 0.35:
            return ('A', conf * 0.90,
                    f"'{pred}' matches Client A's animal-heavy distribution")

        if pred in UNSEEN_CLASSES and conf > 0.30:
            return ('E', conf * 0.85,
                    f"'{pred}' resembles Client E's unseen distribution")

        if corruption:
            ctype, intensity = corruption
            if ctype == 'noise' and intensity > 0.45:
                return ('C', intensity * 0.88,
                        "High noise level matches Client C's degraded data regime")
            if ctype == 'brightness' and intensity > 0.35:
                return ('D', intensity * 0.85,
                        "Brightness shift matches Client D's augmented data regime")

        if stats.prediction_entropy > 1.8:
            return ('E', 0.50,
                    "High prediction uncertainty — resembles unseen Client E distribution")

        return ('E', 0.45, "Distribution best matches the unseen client profile")

    def _get_contributing(
        self,
        stats: ImageStats,
        nearest: str,
        corruption: Optional[tuple[str, float]],
    ) -> list[str]:
        clients = [nearest]
        if corruption:
            ctype, _ = corruption
            if ctype == 'noise'      and nearest != 'C': clients.append('C')
            if ctype == 'brightness' and nearest != 'D': clients.append('D')
        return clients

    def _get_dominant_classes(self, predictions: dict) -> list[str]:
        seen: list[str] = []
        for v in predictions.values():
            if isinstance(v, dict) and 'prediction' in v:
                p = v['prediction']
                if p not in seen:
                    seen.append(p)
        return seen[:3]

    def _compute_robustness(
        self,
        predictions: dict,
        corruption: Optional[tuple[str, float]],
    ) -> dict[str, int]:
        scores: dict[str, int] = {}
        PENALTIES = {'flex': 12, 'moon': 22, 'fedavg': 38}
        for method in ('flex', 'fedavg', 'moon'):
            p = predictions.get(method, {})
            if not isinstance(p, dict):
                continue
            conf = float(p.get('confidence', 0.5))
            base = int(conf * 100)
            if corruption:
                _, intensity = corruption
                base = max(0, base - int(PENALTIES.get(method, 25) * intensity))
            scores[method] = min(100, base)
        return scores
