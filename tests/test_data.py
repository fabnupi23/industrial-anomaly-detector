from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iad.data import skab
from iad.data.preprocessing import (
    Detrend,
    StandardScaler,
    split_chronological,
    to_point_scores,
    windows,
    windows_from_segments,
)
from iad.data.schema import (
    LABEL,
    SENSORS,
    Dataset,
    SchemaError,
    Segment,
    normalize_columns,
    validate_frame,
)
from iad.data.simulator import Fault, FaultWindow, simulate, simulate_dataset

SKAB_HEADER = (
    "datetime;Accelerometer1RMS;Accelerometer2RMS;Current;Pressure;Temperature;"
    "Thermocouple;Voltage;Volume Flow RateRMS"
)


def frame(n: int = 5) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="s")
    return pd.DataFrame(
        {s: np.arange(n, dtype=float) + i for i, s in enumerate(SENSORS)}, index=idx
    )


# --------------------------------------------------------------------------- schema


def test_validate_frame_accepts_and_casts_labels():
    f = frame().assign(**{LABEL: [0, 1, None, 0, 1]})
    out = validate_frame(f)
    assert list(out.columns) == [*SENSORS, LABEL]
    assert out[LABEL].tolist() == [0, 1, 0, 0, 1]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.drop(columns=["pressure"]), "missing sensor columns: pressure"),
        (
            lambda f: f.assign(current=[1, 2, np.inf, 4, 5]),
            "non-finite value in 'current' at row 2",
        ),
        (lambda f: f.assign(voltage=["1", "x", "3", "4", "5"]), "'voltage' at row 1"),
        (lambda f: f.iloc[::-1], "increasing order"),
    ],
)
def test_validate_frame_rejects(mutate, message):
    with pytest.raises(SchemaError, match=message):
        validate_frame(mutate(frame()))


def test_normalize_columns_maps_skab_names():
    f = pd.DataFrame(columns=["Accelerometer1RMS", "Volume Flow RateRMS", "other"])
    assert list(normalize_columns(f).columns) == ["accel1_rms", "flow_rate", "other"]


def test_segment_helpers_and_dataset_lookup():
    labelled = Segment("a/1", frame().assign(**{LABEL: [0, 0, 1, 1, 0]}), group="a")
    unlabelled = Segment("b/1", frame())
    assert labelled.values.shape == (5, len(SENSORS))
    assert labelled.labels.tolist() == [0, 0, 1, 1, 0]
    assert unlabelled.labels.tolist() == [0] * 5
    assert len(labelled.head(2).frame) == 2
    assert len(labelled.tail_from(2).frame) == 3
    data = Dataset("d", normal=[unlabelled], experiments=[labelled])
    assert data.experiment("a/1") is labelled
    with pytest.raises(KeyError, match="unknown experiment"):
        data.experiment("zzz")


# ----------------------------------------------------------------------------- SKAB


def skab_csv(n: int, anomaly_at: int | None) -> bytes:
    lines = [SKAB_HEADER + (";anomaly;changepoint" if anomaly_at is not None else "")]
    for i in range(n):
        values = ";".join(
            f"{v + 0.01 * i:.4f}" for v in (0.2, 0.27, 2.1, 0.38, 89.0, 26.8, 238.0, 122.0)
        )
        row = f"2020-03-09 10:{i // 60:02d}:{i % 60:02d};{values}"
        if anomaly_at is not None:
            row += f";{1.0 if i >= anomaly_at else 0.0};0.0"
        lines.append(row)
    return ("\n".join(lines) + "\n").encode()


@pytest.fixture
def fake_skab(monkeypatch):
    files = {
        "anomaly-free/anomaly-free.csv": skab_csv(60, None),
        "valve1/0.csv": skab_csv(40, 30),
        "valve1/10.csv": skab_csv(40, 20),
        "other/2.csv": skab_csv(40, 35),
    }
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    monkeypatch.setattr(skab, "SKAB_FILES", digests)
    fetched: list[str] = []

    def fetch(url: str) -> bytes:
        fetched.append(url)
        return files[url.split("/data/", 1)[1]]

    return files, fetch, fetched


def test_download_verifies_and_skips_valid_files(tmp_path: Path, fake_skab):
    files, fetch, fetched = fake_skab
    assert not skab.is_downloaded(tmp_path)
    assert skab.download_skab(tmp_path, fetch) == len(files)
    assert all(url.startswith(skab.SKAB_BASE_URL) for url in fetched)
    assert skab.is_downloaded(tmp_path)
    assert skab.download_skab(tmp_path, fetch) == 0  # cached and verified
    (tmp_path / "skab" / "valve1" / "0.csv").write_bytes(b"corrupt")
    assert skab.download_skab(tmp_path, fetch) == 1  # re-fetched


def test_download_rejects_tampered_content(tmp_path: Path, fake_skab):
    with pytest.raises(skab.IntegrityError, match="checksum mismatch for downloaded"):
        skab.download_skab(tmp_path, lambda url: b"evil")
    assert not (tmp_path / "skab" / "valve1" / "0.csv").exists()


def test_load_skab_parses_orders_and_verifies(tmp_path: Path, fake_skab):
    _, fetch, _ = fake_skab
    with pytest.raises(FileNotFoundError, match="iad data download"):
        skab.load_skab(tmp_path)
    skab.download_skab(tmp_path, fetch)
    data = skab.load_skab(tmp_path)
    assert data.name == "skab"
    assert [s.name for s in data.normal] == ["anomaly-free/anomaly-free"]
    assert [s.name for s in data.experiments] == ["other/2", "valve1/0", "valve1/10"]
    segment = data.experiment("valve1/0")
    assert list(segment.frame.columns) == [*SENSORS, LABEL]
    assert segment.labels.sum() == 10
    assert data.normal[0].labels.sum() == 0
    assert isinstance(segment.frame.index, pd.DatetimeIndex)
    (tmp_path / "skab" / "other" / "2.csv").write_bytes(skab_csv(40, 1))
    with pytest.raises(skab.IntegrityError, match=r"cached SKAB file other/2\.csv"):
        skab.load_skab(tmp_path)
    assert skab.load_skab(tmp_path, verify=False).experiment("other/2").labels.sum() == 39


def test_pinned_registry_is_complete():
    assert len(skab.SKAB_FILES) == 35
    assert skab.NORMAL_FILE in skab.SKAB_FILES
    assert all(len(d) == 64 for d in skab.SKAB_FILES.values())


# ------------------------------------------------------------------------ simulator


def test_simulation_is_deterministic_and_labelled():
    a = simulate(300, seed=1, faults=(FaultWindow(Fault.VALVE_CLOSURE, 100, 50),))
    b = simulate(300, seed=1, faults=(FaultWindow(Fault.VALVE_CLOSURE, 100, 50),))
    pd.testing.assert_frame_equal(a, b)
    assert a[LABEL].sum() == 50
    assert a[LABEL].iloc[100] == 1
    assert a[LABEL].iloc[150] == 0
    assert list(a.columns) == [*SENSORS, LABEL]
    assert simulate(300, seed=2)[LABEL].sum() == 0


@pytest.mark.parametrize(
    ("fault", "sensor", "direction"),
    [
        (Fault.VALVE_CLOSURE, "flow_rate", -1),
        (Fault.VALVE_CLOSURE, "pressure", 1),
        (Fault.CAVITATION, "accel2_rms", 1),
        (Fault.OVERHEATING, "temperature", 1),
        (Fault.ROTOR_IMBALANCE, "accel1_rms", 1),
        (Fault.CURRENT_SPIKES, "current", 1),
    ],
)
def test_each_fault_moves_its_sensor(fault, sensor, direction):
    clean = simulate(600, seed=5)
    faulty = simulate(600, seed=5, faults=(FaultWindow(fault, 300, 300),))
    delta = faulty[sensor].iloc[400:].mean() - clean[sensor].iloc[400:].mean()
    assert np.sign(delta) == direction


def test_stuck_sensor_freezes_and_empty_window_is_ignored():
    stuck = simulate(400, seed=4, faults=(FaultWindow(Fault.STUCK_SENSOR, 200, 100),))
    assert stuck["pressure"].iloc[200:300].nunique() == 1
    beyond = simulate(100, seed=4, faults=(FaultWindow(Fault.OVERHEATING, 500, 10),))
    assert beyond[LABEL].sum() == 0


def test_simulated_dataset_structure():
    data = simulate_dataset(
        seed=1, normal_points=300, experiment_points=240, experiments_per_fault=2
    )
    assert data.name == "simulator"
    assert len(data.normal) == 1
    assert len(data.experiments) == 2 * len(Fault)
    assert {s.group for s in data.experiments} == {f.value for f in Fault}
    assert all(s.labels.sum() > 0 for s in data.experiments)


# -------------------------------------------------------------------- preprocessing


def test_scaler_roundtrip_and_constant_sensor():
    data = np.column_stack([np.arange(10.0), np.full(10, 3.0)])
    scaler = StandardScaler.fit([data[:5], data[5:]])
    z = scaler.transform(data)
    assert np.allclose(z[:, 0].mean(), 0)
    assert np.allclose(z[:, 0].std(), 1)
    assert np.allclose(z[:, 1], 0)  # constant sensor kept at unit scale, no division by zero
    restored = StandardScaler.from_dict(scaler.to_dict())
    assert np.allclose(restored.transform(data), z)


def test_windows_are_causal_views():
    data = np.arange(12.0).reshape(6, 2)
    w = windows(data, 3)
    assert w.shape == (4, 3, 2)
    assert np.array_equal(w[0], data[0:3])
    assert np.array_equal(w[-1], data[3:6])
    assert windows(data, 7).shape == (0, 7, 2)
    with pytest.raises(ValueError, match="2-D"):
        windows(np.arange(5.0), 2)


def test_windows_never_span_segments():
    a, b = np.zeros((4, 1)), np.ones((3, 1))
    w = windows_from_segments([a, b, np.ones((1, 1))], 3)
    assert w.shape == (2 + 1, 3, 1)
    assert {float(x.mean()) for x in w} == {0.0, 1.0}
    with pytest.raises(ValueError, match="no segment has at least 9"):
        windows_from_segments([a], 9)


def test_point_scores_and_chronological_split():
    scores = to_point_scores(np.array([1.0, 2.0]), 4, 3)
    assert np.isnan(scores[:2]).all()
    assert scores[2:].tolist() == [1.0, 2.0]
    train, hold = split_chronological([np.arange(10), np.arange(5)], 0.2)
    assert [len(t) for t in train] == [8, 4]
    assert [len(h) for h in hold] == [2, 1]
    assert hold[0].tolist() == [8, 9]


def test_detrend_removes_slow_drift_causally():
    n = 600
    drift = np.linspace(0, 30, n)
    values = np.column_stack([drift if s == "temperature" else np.zeros(n) for s in SENSORS])
    detrend = Detrend(("temperature",), window=60)
    out = detrend.apply(values, SENSORS)
    j = SENSORS.index("temperature")
    assert abs(out[200:, j]).max() < 1.6  # the trend is gone, a small lag offset remains
    assert np.array_equal(out[:, 0], values[:, 0])  # other sensors untouched
    future_changed = values.copy()
    future_changed[400:, j] += 100
    assert np.array_equal(detrend.apply(future_changed, SENSORS)[:400, j], out[:400, j])
    assert Detrend().apply(values, SENSORS) is values
    assert Detrend.from_dict(detrend.to_dict()) == detrend
    assert Detrend.from_dict(None) == Detrend()
