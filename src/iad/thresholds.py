"""Decision thresholds.

The operational threshold is calibrated on held-out **normal** data only: it is the score
that a chosen fraction of normal behaviour stays below (e.g. the 99th percentile means
roughly 1 % false alarms on data like the calibration set). Labels from the evaluation set are
never used to set it; doing so would report an optimistic score no deployment could achieve.

``best_f1_threshold`` exists only to report the *ceiling* a perfectly tuned threshold would
reach, which separates "the scores do not rank anomalies well" from "the calibration is off".
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def finite(scores: np.ndarray) -> np.ndarray:
    return scores[np.isfinite(scores)]


def quantile_threshold(scores: np.ndarray, quantile: float) -> float:
    if not 0.5 <= quantile < 1.0:
        raise ValueError("quantile must be in [0.5, 1)")
    values = finite(scores)
    if values.size == 0:
        raise ValueError(
            "no finite calibration scores (is the calibration data shorter than the window?)"
        )
    return float(np.quantile(values, quantile))


def best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """The threshold maximising point-wise F1 on labelled data (reference only)."""
    mask = np.isfinite(scores)
    y, s = labels[mask], scores[mask]
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan"), float("nan")
    precision, recall, thresholds = precision_recall_curve(y, s)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )[:-1]
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])
