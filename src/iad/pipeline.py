"""A deployable detector: preprocessing + scaler + detector + calibrated threshold.

Two normalisation modes:

* **fixed** (default): one scaler fitted on the training data and applied to every stream;
* **baseline** (``baseline_points=N``): every stream is standardised with the statistics of
  its own first ``N`` points, its *baseline period* (e.g. the first minutes after start-up or
  maintenance). The detector then learns what deviations from a stream's own baseline look
  like, which removes day-to-day offsets between recordings. Points inside the baseline
  period are scored but never flagged.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from iad.data.preprocessing import Detrend, StandardScaler, split_chronological
from iad.data.schema import SENSORS
from iad.models.base import Detector
from iad.thresholds import finite, quantile_threshold


@dataclass
class AnomalyPipeline:
    detector: Detector
    scaler: StandardScaler
    threshold: float
    quantile: float
    sensors: tuple[str, ...] = SENSORS
    training: dict[str, Any] = field(default_factory=dict)
    detrend: Detrend = field(default_factory=Detrend)
    baseline_points: int | None = None

    @property
    def window(self) -> int:
        return self.detector.window

    @classmethod
    def fit(
        cls,
        detector: Detector,
        normal: list[np.ndarray],
        *,
        calibration_fraction: float = 0.2,
        quantile: float = 0.99,
        detrend: Detrend | None = None,
        baseline_points: int | None = None,
    ) -> AnomalyPipeline:
        """Fits on normal data; the last ``calibration_fraction`` of each segment is held
        out for early stopping and for calibrating the threshold."""
        if not 0.05 <= calibration_fraction <= 0.5:
            raise ValueError("calibration_fraction must be between 0.05 and 0.5")
        detrend = detrend or Detrend()
        unknown = set(detrend.sensors) - set(SENSORS)
        if unknown:
            raise ValueError(f"unknown sensors to detrend: {', '.join(sorted(unknown))}")
        normal = [detrend.apply(n, SENSORS) for n in normal]
        train, calibration = split_chronological(normal, calibration_fraction)
        if not any(len(c) >= detector.window for c in calibration):
            raise ValueError(
                f"calibration data is shorter than the window ({detector.window} points)"
            )
        if baseline_points is not None:
            if baseline_points < 2 * detector.window:
                raise ValueError("baseline_points must be at least twice the window")
            # Each segment is standardised with its own baseline, estimated only from its
            # training part, so calibration points always lie outside the baseline.
            local = [StandardScaler.fit([t[:baseline_points]]) for t in train]
            train_s = [sc.transform(t) for sc, t in zip(local, train, strict=True)]
            calib_s = [sc.transform(c) for sc, c in zip(local, calibration, strict=True)]
            scaler = StandardScaler(np.zeros(len(SENSORS)), np.ones(len(SENSORS)))
        else:
            scaler = StandardScaler.fit(train)
            train_s = [scaler.transform(t) for t in train]
            calib_s = [scaler.transform(c) for c in calibration]
        started = time.perf_counter()
        report = detector.fit(train_s, calib_s)
        seconds = time.perf_counter() - started
        calib_scores = np.concatenate(
            [finite(detector.score(c)) for c in calib_s if len(c) >= detector.window]
        )
        threshold = quantile_threshold(calib_scores, quantile)
        return cls(
            detector=detector,
            scaler=scaler,
            threshold=threshold,
            quantile=quantile,
            detrend=detrend,
            baseline_points=baseline_points,
            training={
                "train_points": int(sum(len(t) for t in train)),
                "calibration_points": int(sum(len(c) for c in calibration)),
                "fit_seconds": round(seconds, 3),
                "report": report,
            },
        )

    def score(self, values: np.ndarray) -> np.ndarray:
        if values.ndim != 2 or values.shape[1] != len(self.sensors):
            raise ValueError(f"expected shape (n, {len(self.sensors)})")
        prepared = self.detrend.apply(values, self.sensors)
        if self.baseline_points is None:
            return self.detector.score(self.scaler.transform(prepared))
        if len(values) < self.baseline_points:
            raise ValueError(
                f"this model needs at least {self.baseline_points} readings (its baseline period)"
            )
        local = StandardScaler.fit([prepared[: self.baseline_points]])
        return self.detector.score(local.transform(prepared))

    @property
    def min_points(self) -> int:
        return max(self.window, self.baseline_points or 0)

    def flag(self, scores: np.ndarray) -> np.ndarray:
        """Alarms for scores of one stream; never inside its baseline period."""
        flags = np.asarray(
            np.isfinite(scores) & (np.nan_to_num(scores, nan=-np.inf) >= self.threshold), dtype=bool
        )
        if self.baseline_points is not None:
            flags[: self.baseline_points] = False
        return flags

    def predict(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = self.score(values)
        return scores, self.flag(scores)
