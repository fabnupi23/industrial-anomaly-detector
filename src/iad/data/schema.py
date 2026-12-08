"""The sensor schema shared by every dataset, model and API payload."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Snake-case names used everywhere inside the package; SKAB column names map onto them.
SENSORS: tuple[str, ...] = (
    "accel1_rms",
    "accel2_rms",
    "current",
    "pressure",
    "temperature",
    "thermocouple",
    "voltage",
    "flow_rate",
)

SENSOR_INFO: dict[str, tuple[str, str]] = {
    "accel1_rms": ("Vibration RMS (accelerometer 1)", "g"),
    "accel2_rms": ("Vibration RMS (accelerometer 2)", "g"),
    "current": ("Motor current", "A"),
    "pressure": ("Loop pressure", "bar"),
    "temperature": ("Motor temperature", "°C"),
    "thermocouple": ("Fluid temperature", "°C"),
    "voltage": ("Motor voltage", "V"),
    "flow_rate": ("Volume flow rate (RMS)", "L/min"),
}

SKAB_COLUMNS: dict[str, str] = {
    "Accelerometer1RMS": "accel1_rms",
    "Accelerometer2RMS": "accel2_rms",
    "Current": "current",
    "Pressure": "pressure",
    "Temperature": "temperature",
    "Thermocouple": "thermocouple",
    "Voltage": "voltage",
    "Volume Flow RateRMS": "flow_rate",
}

LABEL = "anomaly"


class SchemaError(ValueError):
    """A frame does not match the sensor schema."""


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Accepts SKAB-style or snake_case columns and returns snake_case."""
    return frame.rename(columns={k: v for k, v in SKAB_COLUMNS.items() if k in frame.columns})


def validate_frame(frame: pd.DataFrame, sensors: tuple[str, ...] = SENSORS) -> pd.DataFrame:
    """Checks sensors are present, numeric and finite, and the index is time-ordered.

    Returns a frame with exactly ``sensors`` (float64) plus the label column when present.
    """
    missing = [s for s in sensors if s not in frame.columns]
    if missing:
        raise SchemaError(f"missing sensor columns: {', '.join(missing)}")
    values: pd.DataFrame = (
        frame[list(sensors)].apply(pd.to_numeric, errors="coerce").astype("float64")
    )
    bad = ~np.isfinite(values.to_numpy())
    if bad.any():
        row, col = np.argwhere(bad)[0]
        raise SchemaError(f"non-numeric or non-finite value in '{sensors[col]}' at row {row}")
    if isinstance(frame.index, pd.DatetimeIndex) and not frame.index.is_monotonic_increasing:
        raise SchemaError("timestamps must be in increasing order")
    out = values
    if LABEL in frame.columns:
        out[LABEL] = frame[LABEL].fillna(0).astype("int8")
    return out


@dataclass(frozen=True)
class Segment:
    """One contiguous recording: a single SKAB experiment or one simulated run."""

    name: str
    frame: pd.DataFrame  # sensors (+ "anomaly" 0/1), DatetimeIndex
    group: str = ""

    @property
    def values(self) -> np.ndarray:
        return self.frame[list(SENSORS)].to_numpy(dtype=np.float64)

    @property
    def labels(self) -> np.ndarray:
        if LABEL not in self.frame.columns:
            return np.zeros(len(self.frame), dtype=np.int8)
        return self.frame[LABEL].to_numpy(dtype=np.int8)

    def head(self, n: int) -> Segment:
        return Segment(self.name, self.frame.iloc[:n], self.group)

    def tail_from(self, n: int) -> Segment:
        return Segment(self.name, self.frame.iloc[n:], self.group)


@dataclass(frozen=True)
class Dataset:
    """Normal recordings for training and labelled experiments for evaluation."""

    name: str
    normal: list[Segment]
    experiments: list[Segment] = field(default_factory=list)

    def experiment(self, name: str) -> Segment:
        for segment in self.experiments:
            if segment.name == name:
                return segment
        raise KeyError(f"unknown experiment: {name}")
