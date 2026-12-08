"""Data access for the dashboard, free of Streamlit so it can be tested directly."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from iad.bundle import BundleError, list_bundles, load_bundle
from iad.config import Settings
from iad.data.schema import LABEL, SENSORS, Dataset, SchemaError, normalize_columns, validate_frame
from iad.data.simulator import simulate_dataset
from iad.data.skab import is_downloaded, load_skab
from iad.evaluation import runs
from iad.experiments import leaderboard, load_runs
from iad.pipeline import AnomalyPipeline


def available_datasets(settings: Settings) -> list[str]:
    names = ["simulator"]
    if is_downloaded(settings.data_dir):
        names.insert(0, "skab")
    return names


def get_dataset(name: str, data_dir: Path) -> Dataset:
    return load_skab(data_dir) if name == "skab" else simulate_dataset()


@dataclass
class LocalModel:
    pipeline: AnomalyPipeline
    manifest: dict[str, Any]


def load_models(settings: Settings) -> tuple[dict[str, LocalModel], list[str]]:
    key = settings.model_signing_key.get_secret_value() if settings.model_signing_key else None
    models: dict[str, LocalModel] = {}
    failed: list[str] = []
    for directory in list_bundles(settings.models_dir):
        try:
            pipeline, manifest = load_bundle(directory, signing_key=key)
        except (BundleError, ValueError, KeyError, OSError):
            failed.append(directory.name)
            continue
        models[manifest["name"]] = LocalModel(pipeline, manifest)
    return models, failed


def get_leaderboard(settings: Settings) -> tuple[pd.DataFrame, list[dict[str, Any]], str]:
    """Rows from local runs when present, otherwise the committed leaderboard file."""
    runs_ = load_runs(settings.runs_dir)
    if runs_:
        return pd.DataFrame(leaderboard(runs_)), runs_, f"runs in {settings.runs_dir}"
    if settings.leaderboard_file.is_file():
        rows = json.loads(settings.leaderboard_file.read_text(encoding="utf-8"))
        return pd.DataFrame(rows), [], str(settings.leaderboard_file)
    return pd.DataFrame(), [], "no results yet"


def events_table(index: pd.Index, scores: np.ndarray, flags: np.ndarray) -> pd.DataFrame:
    rows = [
        {
            "start": index[s],
            "end": index[e],
            "duration_s": e - s + 1,
            "max_score": float(np.nanmax(scores[s : e + 1])),
        }
        for s, e in runs(flags)
    ]
    return pd.DataFrame(rows, columns=["start", "end", "duration_s", "max_score"])


def parse_upload(raw: bytes, max_rows: int) -> pd.DataFrame:
    """Reads a CSV in SKAB format (``;``) or plain CSV with snake_case or SKAB headers."""
    text = raw.decode("utf-8-sig", errors="strict")
    sep = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    frame = pd.read_csv(io.StringIO(text), sep=sep, nrows=max_rows + 1)
    if len(frame) > max_rows:
        raise SchemaError(f"the file has more than {max_rows} rows")
    frame = normalize_columns(frame)
    time_col = next((c for c in ("timestamp", "datetime") if c in frame.columns), None)
    if time_col is None:
        raise SchemaError("a 'timestamp' (or SKAB 'datetime') column is required")
    frame.index = pd.to_datetime(frame.pop(time_col), utc=False)
    frame.index.name = "timestamp"
    frame = frame.drop(columns=["changepoint"], errors="ignore")
    return validate_frame(frame)


def score_via_api(settings: Settings, model: str, frame: pd.DataFrame) -> dict[str, Any]:
    assert settings.api_url
    stamps = pd.DatetimeIndex(frame.index)
    values = frame[list(SENSORS)].to_numpy(dtype=np.float64)
    readings = [
        {"timestamp": ts.isoformat(), **dict(zip(SENSORS, map(float, row), strict=True))}
        for ts, row in zip(stamps, values, strict=True)
    ]
    headers = {}
    if settings.dashboard_api_key:
        headers["X-API-Key"] = settings.dashboard_api_key.get_secret_value()
    response = httpx.post(
        f"{settings.api_url.rstrip('/')}/api/v1/models/{model}/score",
        json={"readings": readings},
        headers=headers,
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()  # type: ignore[no-any-return]


def score_frame(
    settings: Settings, model: str, frame: pd.DataFrame, pipeline: AnomalyPipeline | None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Scores, alarm flags and threshold, from a local pipeline or else the scoring API."""
    if pipeline is not None:
        scores, flags = pipeline.predict(frame[list(SENSORS)].to_numpy())
        return scores, flags, pipeline.threshold
    result = score_via_api(settings, model, frame)
    points = result["points"]
    scores = np.array([np.nan if p["score"] is None else p["score"] for p in points], dtype=float)
    flags = np.array([p["is_anomaly"] for p in points], dtype=bool)
    return scores, flags, float(result["threshold"])


def list_api_models(settings: Settings) -> list[str]:
    assert settings.api_url
    headers = {}
    if settings.dashboard_api_key:
        headers["X-API-Key"] = settings.dashboard_api_key.get_secret_value()
    response = httpx.get(
        f"{settings.api_url.rstrip('/')}/api/v1/models", headers=headers, timeout=10.0
    )
    response.raise_for_status()
    return [m["name"] for m in response.json()]


def has_labels(frame: pd.DataFrame) -> bool:
    return LABEL in frame.columns and frame[LABEL].sum() > 0
