"""Scaling and sliding windows.

Scaling statistics are fitted on normal training data only. Windows are *causal*: the
window ending at point ``t`` covers ``t - w + 1 .. t``, so a score at ``t`` never uses
the future, exactly as it would on a live stream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class StandardScaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, segments: list[np.ndarray]) -> StandardScaler:
        data = np.concatenate(segments, axis=0)
        std = data.std(axis=0)
        # A constant sensor in training would divide by zero; keep it at unit scale.
        std = np.where(std < 1e-9, 1.0, std)
        return cls(mean=data.mean(axis=0), std=std)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray((values - self.mean) / self.std, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StandardScaler:
        return cls(mean=np.asarray(data["mean"], float), std=np.asarray(data["std"], float))


def windows(values: np.ndarray, window: int) -> np.ndarray:
    """(n, f) → (n - window + 1, window, f), a read-only view without copying."""
    if values.ndim != 2:
        raise ValueError("expected a 2-D array of shape (points, sensors)")
    if len(values) < window:
        return np.empty((0, window, values.shape[1]), dtype=values.dtype)
    return sliding_window_view(values, window, axis=0).transpose(0, 2, 1)


def windows_from_segments(segments: list[np.ndarray], window: int) -> np.ndarray:
    """Windows never span two segments (two recordings are not one time series)."""
    parts = [windows(s, window) for s in segments if len(s) >= window]
    if not parts:
        raise ValueError(f"no segment has at least {window} points")
    return np.concatenate(parts, axis=0)


def to_point_scores(window_scores: np.ndarray, n_points: int, window: int) -> np.ndarray:
    """Assigns each window's score to its last point; the first ``window - 1`` are NaN."""
    scores = np.full(n_points, np.nan)
    scores[window - 1 :] = window_scores
    return scores


def split_chronological(
    segments: list[np.ndarray], fraction: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Splits each segment into (first ``1 - fraction``, last ``fraction``)."""
    train: list[np.ndarray] = []
    holdout: list[np.ndarray] = []
    for segment in segments:
        cut = round(len(segment) * (1.0 - fraction))
        train.append(segment[:cut])
        holdout.append(segment[cut:])
    return train, holdout


@dataclass(frozen=True)
class Detrend:
    """Removes slow drift from selected sensors: ``x_t - mean(x_{t-L+1..t})`` (causal).

    Thermal sensors warm up over a recording; that drift is normal behaviour, yet on a raw
    scale it looks like a fault. Subtracting a causal rolling mean keeps fast changes (a real
    overheating, a valve closing) and removes the slow trend. The first points of a stream use
    the mean of the points seen so far.
    """

    sensors: tuple[str, ...] = field(default_factory=tuple)
    window: int = 120

    def apply(self, values: np.ndarray, columns: tuple[str, ...]) -> np.ndarray:
        if not self.sensors:
            return values
        out = values.astype(np.float64, copy=True)
        for sensor in self.sensors:
            j = columns.index(sensor)
            trend = pd.Series(out[:, j]).rolling(self.window, min_periods=1).mean().to_numpy()
            out[:, j] = out[:, j] - trend
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"sensors": list(self.sensors), "window": self.window}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Detrend:
        if not data:
            return cls()
        return cls(sensors=tuple(data.get("sensors", ())), window=int(data.get("window", 120)))
