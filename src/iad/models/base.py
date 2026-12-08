"""The interface every detector implements.

Detectors see *scaled* sensor values and produce one anomaly score per point, higher meaning
more anomalous. They are unsupervised: ``fit`` only ever receives normal data, and the
decision threshold is calibrated outside the detector (see :mod:`iad.thresholds`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np

from iad.data.preprocessing import to_point_scores, windows


class Detector(ABC):
    kind: ClassVar[str]

    def __init__(self, window: int, seed: int = 42) -> None:
        if window < 1:
            raise ValueError("window must be at least 1")
        self.window = window
        self.seed = seed
        self.fitted = False

    @abstractmethod
    def fit(self, train: list[np.ndarray], val: list[np.ndarray]) -> dict[str, Any]:
        """Learns normal behaviour from scaled normal segments; returns a training report."""

    @abstractmethod
    def score_windows(self, batch: np.ndarray) -> np.ndarray:
        """(k, window, sensors) → (k,) anomaly scores."""

    @abstractmethod
    def params(self) -> dict[str, Any]:
        """Hyper-parameters needed to rebuild the detector (stored in the bundle manifest)."""

    @abstractmethod
    def save(self, directory: Path) -> list[str]:
        """Writes learned state into ``directory``; returns the file names written."""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path, window: int, params: dict[str, Any]) -> Self:
        """Rebuilds a fitted detector from :meth:`save` output."""

    def score(self, values: np.ndarray) -> np.ndarray:
        """(n, sensors) → (n,) point scores; NaN until a full window is available."""
        self._require_fitted()
        return to_point_scores(
            self.score_windows(windows(values, self.window)), len(values), self.window
        )

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError(f"{self.kind} detector is not fitted")
