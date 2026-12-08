"""A small, deterministic simulator of a pump loop with injectable faults.

It produces the same eight sensors as SKAB at 1 Hz, so every model, the API and the dashboard
can run without downloading anything (tests, CI and the Docker smoke test use it). The
physics is deliberately simple but keeps the couplings detectors should learn:

* pump speed drives flow (linear), pressure (quadratic), current and vibration;
* motor temperature follows the current with a first-order thermal lag;
* faults change those relationships gradually, not as step changes.

Results on simulated data are reported separately from SKAB and never mixed with it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

from iad.data.schema import LABEL, SENSORS, Dataset, Segment


class Fault(StrEnum):
    VALVE_CLOSURE = "valve_closure"  # flow drops, pressure rises, motor unloads
    CAVITATION = "cavitation"  # vibration and flow turbulence rise
    OVERHEATING = "overheating"  # motor temperature ramps up
    ROTOR_IMBALANCE = "rotor_imbalance"  # periodic vibration, slightly higher current
    STUCK_SENSOR = "stuck_sensor"  # the pressure transmitter freezes
    CURRENT_SPIKES = "current_spikes"  # electrical transients


@dataclass(frozen=True)
class FaultWindow:
    fault: Fault
    start: int
    duration: int


START = pd.Timestamp("2026-01-05 08:00:00")


def _ramp(n: int, onset: int) -> np.ndarray:
    """0 → 1 over ``onset`` points, then flat: faults develop, they do not jump."""
    return np.clip(np.arange(n) / max(onset, 1), 0.0, 1.0)


def simulate(
    n_points: int, *, seed: int, faults: tuple[FaultWindow, ...] = (), start: pd.Timestamp = START
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n_points, dtype=np.float64)

    # Pump speed: slow duty-cycle oscillation plus an Ornstein-Uhlenbeck wander.
    ou = np.zeros(n_points)
    for i in range(1, n_points):
        ou[i] = ou[i - 1] * 0.995 + rng.normal(0.0, 0.002)
    speed = 1.0 + 0.03 * np.sin(2 * np.pi * t / 1800.0 + rng.uniform(0, 2 * np.pi)) + ou

    flow = 122.0 * speed + rng.normal(0.0, 1.2, n_points)
    pressure = 0.38 * speed**2 + rng.normal(0.0, 0.02, n_points)
    current = 2.17 * speed**1.5 + rng.normal(0.0, 0.04, n_points)
    voltage = 238.0 + rng.normal(0.0, 1.0, n_points)
    thermocouple = 26.8 + 0.4 * t / max(n_points, 1) + rng.normal(0.0, 0.05, n_points)
    accel1 = 0.20 * speed + rng.normal(0.0, 0.008, n_points)
    accel2 = 0.27 * speed + rng.normal(0.0, 0.010, n_points)
    labels = np.zeros(n_points, dtype=np.int8)
    temp_offset = np.zeros(n_points)

    for window in faults:
        sl = slice(window.start, min(window.start + window.duration, n_points))
        n = sl.stop - sl.start
        if n <= 0:
            continue
        ramp = _ramp(n, onset=min(60, n))
        labels[sl] = 1
        match window.fault:
            case Fault.VALVE_CLOSURE:
                flow[sl] *= 1.0 - 0.30 * ramp
                pressure[sl] += 0.22 * ramp
                current[sl] *= 1.0 - 0.07 * ramp
            case Fault.CAVITATION:
                accel1[sl] += 0.05 * ramp + rng.normal(0.0, 0.025, n) * ramp
                accel2[sl] += 0.07 * ramp + rng.normal(0.0, 0.03, n) * ramp
                flow[sl] += rng.normal(0.0, 4.0, n) * ramp
            case Fault.OVERHEATING:
                temp_offset[sl] += 9.0 * np.linspace(0.0, 1.0, n)
            case Fault.ROTOR_IMBALANCE:
                wobble = 0.5 + 0.5 * np.sin(2 * np.pi * np.arange(n) / 20.0)
                accel1[sl] += 0.06 * ramp * wobble
                accel2[sl] += 0.04 * ramp * wobble
                current[sl] += 0.12 * ramp
            case Fault.STUCK_SENSOR:
                pressure[sl] = pressure[sl.start]
            case Fault.CURRENT_SPIKES:
                hits = rng.random(n) < 0.08
                current[sl] += hits * rng.uniform(0.6, 1.2, n)

    # Motor temperature: first-order lag towards an equilibrium set by the current.
    temperature = np.empty(n_points)
    level = 70.0 + 9.0 * current[0]
    for i in range(n_points):
        level += (70.0 + 9.0 * current[i] - level) / 300.0
        temperature[i] = level
    temperature += temp_offset + rng.normal(0.0, 0.08, n_points)

    frame = pd.DataFrame(
        {
            "accel1_rms": accel1,
            "accel2_rms": accel2,
            "current": current,
            "pressure": pressure,
            "temperature": temperature,
            "thermocouple": thermocouple,
            "voltage": voltage,
            "flow_rate": flow,
        },
        index=pd.date_range(start, periods=n_points, freq="s", name="timestamp"),
    )
    frame = frame[list(SENSORS)]
    frame[LABEL] = labels
    return frame


def simulate_dataset(
    *,
    seed: int = 7,
    normal_points: int = 6000,
    experiment_points: int = 1200,
    experiments_per_fault: int = 2,
) -> Dataset:
    """A SKAB-shaped dataset: one long normal run and labelled single-fault experiments."""
    rng = np.random.default_rng(seed)
    normal = Segment("normal/0", simulate(normal_points, seed=seed), group="normal")
    experiments: list[Segment] = []
    for fault in Fault:
        for k in range(experiments_per_fault):
            start = int(rng.integers(experiment_points // 3, experiment_points // 2))
            duration = int(rng.integers(experiment_points // 6, experiment_points // 3))
            frame = simulate(
                experiment_points,
                seed=int(rng.integers(0, 2**31)),
                faults=(FaultWindow(fault, start, duration),),
                start=START + pd.Timedelta(days=1 + len(experiments)),
            )
            experiments.append(Segment(f"{fault.value}/{k}", frame, group=fault.value))
    return Dataset(name="simulator", normal=[normal], experiments=experiments)
