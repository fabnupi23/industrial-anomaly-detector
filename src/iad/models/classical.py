"""Classical detectors: a z-score baseline and Isolation Forest on window features."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from iad.data.preprocessing import windows_from_segments
from iad.models.base import Detector


class ZScoreDetector(Detector):
    """Baseline: the largest absolute z-score across sensors, averaged over the window.

    With data scaled on normal operation, ``|x|`` *is* the z-score, so the only thing to
    learn is nothing at all; it is the yardstick the learned models must beat.
    """

    kind = "zscore"

    def fit(self, train: list[np.ndarray], val: list[np.ndarray]) -> dict[str, Any]:
        self.fitted = True
        return {"windows": int(sum(max(len(s) - self.window + 1, 0) for s in train))}

    def score_windows(self, batch: np.ndarray) -> np.ndarray:
        return np.abs(batch).max(axis=2).mean(axis=1)

    def params(self) -> dict[str, Any]:
        return {}

    def save(self, directory: Path) -> list[str]:
        return []

    @classmethod
    def load(cls, directory: Path, window: int, params: dict[str, Any]) -> Self:
        detector = cls(window=window)
        detector.fitted = True
        return detector


def window_features(batch: np.ndarray) -> np.ndarray:
    """(k, w, f) → (k, 6f): level, spread, range, latest value and trend per sensor."""
    w = batch.shape[1]
    t = np.arange(w, dtype=np.float64) - (w - 1) / 2.0
    denom = float((t**2).sum()) or 1.0
    mean = batch.mean(axis=1)
    slope = np.einsum("t,ktf->kf", t, batch - mean[:, None, :]) / denom
    return np.concatenate(
        [mean, batch.std(axis=1), batch.min(axis=1), batch.max(axis=1), batch[:, -1, :], slope],
        axis=1,
    )


class IsolationForestDetector(Detector):
    """Isolation Forest over hand-crafted window features.

    Points (or windows) that are easy to isolate with random splits are anomalous. Window
    features add context a single reading lacks: trends, variance and ranges.
    """

    kind = "isolation_forest"

    def __init__(
        self,
        window: int,
        seed: int = 42,
        *,
        n_estimators: int = 200,
        max_samples: int | float | str = "auto",
        max_train_windows: int = 20_000,
    ) -> None:
        super().__init__(window, seed)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_train_windows = max_train_windows
        self.model: IsolationForest | None = None

    def fit(self, train: list[np.ndarray], val: list[np.ndarray]) -> dict[str, Any]:
        batch = windows_from_segments(train, self.window)
        if len(batch) > self.max_train_windows:
            idx = np.random.default_rng(self.seed).choice(
                len(batch), self.max_train_windows, replace=False
            )
            batch = batch[np.sort(idx)]
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            random_state=self.seed,
            n_jobs=1,
        ).fit(window_features(batch))
        self.fitted = True
        return {"windows": len(batch), "features": int(batch.shape[2] * 6)}

    def score_windows(self, batch: np.ndarray) -> np.ndarray:
        self._require_fitted()
        assert self.model is not None
        if len(batch) == 0:
            return np.empty(0)
        # score_samples: higher = more normal; negate so higher = more anomalous.
        return -np.asarray(self.model.score_samples(window_features(batch)), dtype=np.float64)

    def params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "max_train_windows": self.max_train_windows,
        }

    def save(self, directory: Path) -> list[str]:
        self._require_fitted()
        joblib.dump(self.model, directory / "model.joblib")
        return ["model.joblib"]

    @classmethod
    def load(cls, directory: Path, window: int, params: dict[str, Any]) -> Self:
        # joblib unpickles: bundles are only loaded after their checksums (and signature,
        # when a signing key is configured) were verified by iad.bundle.
        detector = cls(window=window, **params)
        detector.model = joblib.load(directory / "model.joblib")
        detector.fitted = True
        return detector
