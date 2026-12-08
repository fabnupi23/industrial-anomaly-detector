from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from iad.data.preprocessing import StandardScaler
from iad.data.schema import Dataset
from iad.data.simulator import Fault, FaultWindow, simulate
from iad.models import DETECTORS, build_detector
from iad.models.autoencoder import ConvAutoencoderDetector, LstmAutoencoderDetector
from iad.models.classical import window_features
from tests.conftest import TINY_PARAMS, strong_fault_auc


@pytest.fixture(scope="module")
def scaled(dataset: Dataset):
    normal = dataset.normal[0].values
    scaler = StandardScaler.fit([normal])
    fault = simulate(500, seed=11, faults=(FaultWindow(Fault.VALVE_CLOSURE, 250, 200),))
    return (
        scaler.transform(normal[:1200]),
        scaler.transform(normal[1200:]),
        scaler.transform(fault.drop(columns="anomaly").to_numpy()),
        fault["anomaly"].to_numpy(),
    )


@pytest.mark.parametrize("kind", sorted(TINY_PARAMS))
def test_detectors_rank_a_clear_fault_above_normal(kind, scaled, tmp_path: Path):
    train, val, test, labels = scaled
    window, params = TINY_PARAMS[kind]
    detector = build_detector(kind, window, 42, dict(params))
    with pytest.raises(RuntimeError, match="not fitted"):
        detector.score(test)
    report = detector.fit([train], [val])
    assert isinstance(report, dict)
    scores = detector.score(test)
    assert scores.shape == (len(test),)
    assert np.isnan(scores[: window - 1]).all()
    assert np.isfinite(scores[window - 1 :]).all()
    assert strong_fault_auc(scores, labels) > 0.8

    files = detector.save(tmp_path)
    assert all((tmp_path / f).is_file() for f in files)
    restored = DETECTORS[kind].load(tmp_path, window, detector.params())
    np.testing.assert_allclose(restored.score(test), scores, rtol=1e-6, equal_nan=True)
    assert restored.score_windows(np.empty((0, window, test.shape[1]))).shape == (0,)


def test_autoencoder_is_deterministic_and_stops_early(scaled):
    train, val, test, _ = scaled
    params = {
        "latent": 4,
        "channels": 8,
        "epochs": 30,
        "patience": 1,
        "batch_size": 64,
        "learning_rate": 0.05,
    }
    a = ConvAutoencoderDetector(10, seed=7, **params)
    b = ConvAutoencoderDetector(10, seed=7, **params)
    report = a.fit([train], [val])
    b.fit([train], [val])
    np.testing.assert_array_equal(a.score(test), b.score(test))
    assert report["epochs_run"] < 30  # a high learning rate plateaus quickly
    assert report["best_epoch"] <= report["epochs_run"]
    assert len(report["history"]) == report["epochs_run"]


def test_autoencoder_holds_out_recent_windows_without_validation(scaled):
    train, _, _, _ = scaled
    detector = LstmAutoencoderDetector(10, latent=4, channels=8, epochs=1, val_fraction=0.25)
    report = detector.fit([train], [np.zeros((3, train.shape[1]))])  # too short to use
    total = len(train) - 10 + 1
    assert report["val_windows"] == total - int(total * 0.75)


def test_autoencoder_validation_errors():
    with pytest.raises(ValueError, match="channels"):
        ConvAutoencoderDetector(10, channels=1)
    with pytest.raises(ValueError, match="n_features"):
        ConvAutoencoderDetector.load(Path("."), 10, {"latent": 4})


def test_registry_and_window_validation():
    assert set(DETECTORS) == {"zscore", "isolation_forest", "conv_autoencoder", "lstm_autoencoder"}
    with pytest.raises(ValueError, match="unknown detector 'nope'"):
        build_detector("nope", 10, 0, {})
    with pytest.raises(ValueError, match="window must be at least 1"):
        build_detector("zscore", 0, 0, {})


def test_window_features_shape_and_trend():
    t = np.arange(5.0)
    batch = np.stack([np.column_stack([t, 2 * t + 1, np.full(5, 3.0)])])
    features = window_features(batch)
    assert features.shape == (1, 18)
    mean, std, lo, hi, last, slope = np.split(features[0], 6)
    assert mean.tolist() == [2.0, 5.0, 3.0]
    assert lo.tolist() == [0.0, 1.0, 3.0]
    assert hi.tolist() == [4.0, 9.0, 3.0]
    assert last.tolist() == [4.0, 9.0, 3.0]
    np.testing.assert_allclose(slope, [1.0, 2.0, 0.0])
    assert std[2] == 0.0


def test_isolation_forest_subsamples_large_training_sets(scaled):
    train, val, _, _ = scaled
    detector = build_detector(
        "isolation_forest", 10, 1, {"n_estimators": 10, "max_train_windows": 100}
    )
    assert detector.fit([train], [val])["windows"] == 100
