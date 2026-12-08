"""Evaluation metrics: point-wise, ranking and event-level.

* **Point-wise** (SKAB leaderboard style): precision, recall, F1, FAR = FP / (FP + TN)
  (false alarm rate) and MAR = FN / (FN + TP) (missed alarm rate).
* **Threshold-free ranking**: ROC-AUC and PR-AUC (average precision).
* **Event-level**, closer to what an operator experiences: an anomaly *event* (a run of
  labelled points) is detected if any of its points is flagged; the detection delay is the
  number of points (seconds at 1 Hz) from the event start to the first flag; false-alarm
  events are flagged runs that overlap no labelled event.

Points whose score is NaN (the first ``window - 1`` points of a recording, before a full
window exists) are excluded from point metrics and never count as detections.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of consecutive True values."""
    padded = np.concatenate([[0], flags.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return [(int(s), int(e) - 1) for s, e in zip(edges[::2], edges[1::2], strict=True)]


@dataclass
class SegmentResult:
    """Raw counts for one recording, so results can be aggregated exactly."""

    name: str
    scores: np.ndarray = field(repr=False)
    labels: np.ndarray = field(repr=False)
    predictions: np.ndarray = field(repr=False)
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    events: int = 0
    events_detected: int = 0
    delays: list[int] = field(default_factory=list)
    false_alarm_events: int = 0
    normal_points: int = 0

    def summary(self) -> dict[str, Any]:
        data = {
            k: v for k, v in asdict(self).items() if k not in {"scores", "labels", "predictions"}
        }
        data.update(_point_metrics(self.tp, self.fp, self.tn, self.fn))
        data["event_recall"] = _ratio(self.events_detected, self.events)
        return data


def evaluate_segment(
    name: str, scores: np.ndarray, labels: np.ndarray, threshold: float
) -> SegmentResult:
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    valid = np.isfinite(scores)
    predictions = valid & (np.where(valid, scores, -np.inf) >= threshold)
    y = labels.astype(bool)
    result = SegmentResult(name, scores, labels.astype(np.int8), predictions)
    result.tp = int((predictions & y & valid).sum())
    result.fp = int((predictions & ~y & valid).sum())
    result.tn = int((~predictions & ~y & valid).sum())
    result.fn = int((~predictions & y & valid).sum())
    result.normal_points = int((~y & valid).sum())

    true_events = runs(y)
    result.events = len(true_events)
    for start, end in true_events:
        hits = np.flatnonzero(predictions[start : end + 1])
        if hits.size:
            result.events_detected += 1
            result.delays.append(int(hits[0]))
    for start, end in runs(predictions):
        if not y[start : end + 1].any():
            result.false_alarm_events += 1
    return result


def _ratio(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def _point_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, float | None]:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else (0.0 if tp + fn > 0 else None)
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "far": _ratio(fp, fp + tn),
        "mar": _ratio(fn, fn + tp),
    }


def aggregate(results: list[SegmentResult]) -> dict[str, Any]:
    """Micro-averaged metrics over all recordings (every point weighs the same)."""
    tp = sum(r.tp for r in results)
    fp = sum(r.fp for r in results)
    tn = sum(r.tn for r in results)
    fn = sum(r.fn for r in results)
    scores = np.concatenate([r.scores for r in results]) if results else np.empty(0)
    labels = np.concatenate([r.labels for r in results]) if results else np.empty(0)
    mask = np.isfinite(scores)
    y, s = labels[mask], scores[mask]
    both_classes = 0 < y.sum() < len(y)
    events = sum(r.events for r in results)
    detected = sum(r.events_detected for r in results)
    delays = [d for r in results for d in r.delays]
    false_alarms = sum(r.false_alarm_events for r in results)
    normal_hours = sum(r.normal_points for r in results) / 3600.0
    metrics: dict[str, Any] = {
        "segments": len(results),
        "points": int(mask.sum()),
        "anomalous_points": int(y.sum()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        **_point_metrics(tp, fp, tn, fn),
        "roc_auc": float(roc_auc_score(y, s)) if both_classes else None,
        "pr_auc": float(average_precision_score(y, s)) if both_classes else None,
        "events": events,
        "events_detected": detected,
        "event_recall": _ratio(detected, events),
        "mean_detection_delay_s": float(np.mean(delays)) if delays else None,
        "median_detection_delay_s": float(np.median(delays)) if delays else None,
        "false_alarm_events": false_alarms,
        "false_alarms_per_hour": _ratio(false_alarms, normal_hours),
    }
    return metrics
