from __future__ import annotations

import numpy as np
import pytest

from iad.evaluation import aggregate, evaluate_segment, runs
from iad.thresholds import best_f1_threshold, quantile_threshold


def test_runs_finds_inclusive_spans():
    assert runs(np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=bool)) == [(1, 2), (4, 4), (7, 7)]
    assert runs(np.zeros(3, dtype=bool)) == []


def test_evaluate_segment_counts_by_hand():
    nan = np.nan
    #                 0    1    2    3    4    5    6    7    8    9
    scores = np.array([nan, 0.1, 0.9, 0.2, 0.8, 0.9, 0.1, 0.2, 0.7, 0.1])
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0, 0])
    r = evaluate_segment("s", scores, labels, threshold=0.5)
    # flagged (valid): 2, 4, 5, 8 → TP 4,5; FP 2,8; FN 6; TN 1,3,7,9; point 0 excluded
    assert (r.tp, r.fp, r.fn, r.tn) == (2, 2, 1, 4)
    assert r.events == 1
    assert r.events_detected == 1
    assert r.delays == [0]
    assert r.false_alarm_events == 2  # flags at 2 and at 8 overlap no labelled event
    assert r.normal_points == 6
    summary = r.summary()
    assert summary["precision"] == 0.5
    assert summary["recall"] == pytest.approx(2 / 3)
    assert summary["far"] == pytest.approx(2 / 6)
    assert summary["mar"] == pytest.approx(1 / 3)
    assert summary["event_recall"] == 1.0
    assert "scores" not in summary


def test_detection_delay_and_missed_events():
    labels = np.array([0, 1, 1, 1, 0, 1, 1, 0])
    scores = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=float)
    r = evaluate_segment("s", scores, labels, threshold=0.5)
    assert r.events == 2
    assert r.events_detected == 1
    assert r.delays == [2]


def test_evaluate_segment_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        evaluate_segment("s", np.zeros(3), np.zeros(4), 0.5)


def test_aggregate_is_micro_averaged():
    a = evaluate_segment("a", np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 1, 0, 0]), 0.5)
    b = evaluate_segment("b", np.array([0.9, 0.1, 0.1, 0.1]), np.array([0, 0, 0, 1]), 0.5)
    m = aggregate([a, b])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 4, 1)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["roc_auc"] is not None
    assert m["pr_auc"] is not None
    assert m["events"] == 2
    assert m["events_detected"] == 1
    assert m["mean_detection_delay_s"] == 0.0
    assert m["median_detection_delay_s"] == 0.0
    assert m["false_alarm_events"] == 1
    assert m["false_alarms_per_hour"] == pytest.approx(1 / (5 / 3600))
    assert m["segments"] == 2
    assert m["points"] == 8
    assert m["anomalous_points"] == 3


def test_aggregate_without_anomalies_or_results():
    clean = evaluate_segment("c", np.array([0.1, 0.2]), np.array([0, 0]), 0.5)
    m = aggregate([clean])
    assert m["f1"] is None
    assert m["recall"] is None
    assert m["roc_auc"] is None
    assert m["far"] == 0.0
    assert m["mean_detection_delay_s"] is None
    empty = aggregate([])
    assert empty["points"] == 0
    assert empty["far"] is None
    assert empty["false_alarms_per_hour"] is None
    missed = aggregate([evaluate_segment("m", np.array([0.1, 0.1]), np.array([1, 1]), 0.5)])
    assert missed["f1"] == 0.0
    assert missed["precision"] is None


def test_quantile_threshold():
    scores = np.array([np.nan, *np.arange(101.0)])
    assert quantile_threshold(scores, 0.99) == pytest.approx(99.0)
    with pytest.raises(ValueError, match="quantile"):
        quantile_threshold(scores, 1.0)
    with pytest.raises(ValueError, match="no finite calibration scores"):
        quantile_threshold(np.array([np.nan]), 0.9)


def test_best_f1_threshold_is_an_oracle():
    scores = np.array([np.nan, 0.1, 0.2, 0.8, 0.9])
    labels = np.array([1, 0, 0, 1, 1])
    threshold, f1 = best_f1_threshold(scores, labels)
    assert threshold == pytest.approx(0.8)
    assert f1 == pytest.approx(1.0)
    assert np.isnan(best_f1_threshold(scores, np.zeros(5))[0])
