"""
PlaybackEngine — serves precomputed training round histories.
Loads training_log.json at startup; if absent, returns synthetic curves.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _synthetic_log(total_rounds: int = 20) -> dict:
    """Generate realistic synthetic training history for demo when no log exists."""
    rounds = []
    for r in range(1, total_rounds + 1):
        flex_mean   = round(max(0.10, min(0.82, 0.78 * _sigmoid(0.7 * (r - 8)) + (0.008 if r % 3 else -0.006))), 4)
        moon_mean   = round(max(0.08, min(0.71, 0.67 * _sigmoid(0.7 * (r - 8)) + (0.010 if r % 4 else -0.008))), 4)
        fedavg_mean = round(max(0.06, min(0.60, 0.56 * _sigmoid(0.7 * (r - 8)) + (0.018 if r % 2 else -0.013))), 4)

        # Per-client accuracy spread
        client_acc = {
            "A": {"flex": round(flex_mean + 0.04, 4), "moon": round(moon_mean + 0.02, 4), "fedavg": round(fedavg_mean - 0.05, 4)},
            "B": {"flex": round(flex_mean + 0.02, 4), "moon": round(moon_mean + 0.01, 4), "fedavg": round(fedavg_mean - 0.03, 4)},
            "C": {"flex": round(flex_mean + 0.01, 4), "moon": round(moon_mean + 0.00, 4), "fedavg": round(fedavg_mean - 0.07, 4)},
            "D": {"flex": round(flex_mean - 0.01, 4), "moon": round(moon_mean - 0.02, 4), "fedavg": round(fedavg_mean - 0.04, 4)},
            "E": {"flex": round(flex_mean - 0.04, 4), "moon": round(moon_mean - 0.05, 4), "fedavg": round(fedavg_mean - 0.12, 4)},
        }
        spread_flex   = round(max(0.01, 0.07 * (1 - _sigmoid(0.4 * (r - 6)))), 4)
        spread_fedavg = round(max(0.05, 0.22 + 0.04 * math.sin(r)), 4)
        rounds.append({
            "round":  r,
            "flex":   {"mean_acc": flex_mean,   "spread": spread_flex,   "client_acc": {k: v["flex"]   for k, v in client_acc.items()}},
            "moon":   {"mean_acc": moon_mean,   "spread": 0.09,          "client_acc": {k: v["moon"]   for k, v in client_acc.items()}},
            "fedavg": {"mean_acc": fedavg_mean, "spread": spread_fedavg, "client_acc": {k: v["fedavg"] for k, v in client_acc.items()}},
        })
    return {"rounds": rounds, "total_rounds": total_rounds, "source": "synthetic"}


class PlaybackEngine:
    """Serves training history for round-by-round replay in the frontend."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self._log: dict = {}
        if log_path and log_path.exists():
            try:
                raw = json.loads(log_path.read_text())
                self._log = self._normalise(raw)
                logger.info("PlaybackEngine: loaded %d rounds from %s", len(self._log.get("rounds", [])), log_path)
            except Exception as e:
                logger.warning("PlaybackEngine: failed to load %s — using synthetic: %s", log_path, e)
                self._log = _synthetic_log()
        else:
            self._log = _synthetic_log()
            logger.info("PlaybackEngine: no log file found — synthetic curves active")

    def full_log(self) -> dict:
        return self._log

    def round_data(self, r: int) -> Optional[dict]:
        rounds = self._log.get("rounds", [])
        if 1 <= r <= len(rounds):
            return rounds[r - 1]
        return None

    def total_rounds(self) -> int:
        return self._log.get("total_rounds", len(self._log.get("rounds", [])))

    # ── Normalise legacy format ──────────────────────────────────────────────

    @staticmethod
    def _normalise(raw: dict) -> dict:
        """Accept multiple log formats (old demo format, new format)."""
        if "rounds" in raw and isinstance(raw["rounds"], list):
            first = raw["rounds"][0]
            if isinstance(first, dict) and "flex" in first and isinstance(first["flex"], dict):
                return raw  # already correct format
        # Legacy flat format: rounds is list of {"round":1, "flex":0.3, ...}
        if "rounds" in raw:
            normalised = []
            for r in raw["rounds"]:
                normalised.append({
                    "round":  r.get("round", 0),
                    "flex":   {"mean_acc": r.get("flex", 0), "spread": 0.04, "client_acc": {}},
                    "moon":   {"mean_acc": r.get("moon", 0), "spread": 0.09, "client_acc": {}},
                    "fedavg": {"mean_acc": r.get("fedavg", 0), "spread": 0.18, "client_acc": {}},
                })
            return {"rounds": normalised, "total_rounds": len(normalised), "source": "legacy"}
        return _synthetic_log()
