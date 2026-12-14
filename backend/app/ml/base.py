"""Detector interface. Every anomaly detector (PatchCore, zero-shot, ...) implements this.

Flow per product:
    detector.fit(good_images)          # build memory bank from defect-free images only
    detector.save(path) / load(path)   # persist to models/<product_id>/
    detector.predict(image)            # -> AnomalyResult (score + heatmap)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AnomalyResult:
    score: float  # image-level anomaly score, higher = more anomalous
    heatmap: np.ndarray  # HxW float32 in [0, 1], pixel-level anomaly map
    is_defect: bool  # score >= threshold


class AnomalyDetector(ABC):
    name: str = "base"

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    @abstractmethod
    def fit(self, good_images: list[np.ndarray]) -> None:
        """Learn 'normal' appearance from defect-free RGB images (HxWx3 uint8)."""

    @abstractmethod
    def predict(self, image: np.ndarray) -> AnomalyResult:
        """Score one RGB image (HxWx3 uint8)."""

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @abstractmethod
    def load(self, path: Path) -> None: ...
