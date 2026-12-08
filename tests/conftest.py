"""Shared fixtures: a small simulated plant and tiny trained bundles.

Everything here runs offline in seconds; SKAB is never downloaded by the test suite (its
loader is tested against generated files with their own checksums).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from iad.bundle import save_bundle
from iad.config import Settings
from iad.data.schema import Dataset
from iad.data.simulator import simulate_dataset
from iad.models import build_detector
from iad.pipeline import AnomalyPipeline

API_KEY = "test-api-key-0123456789abcdef"
SIGNING_KEY = "test-signing-key-0123456789abcdef0123"

TINY_PARAMS: dict[str, tuple[int, dict]] = {
    "zscore": (10, {}),
    "isolation_forest": (10, {"n_estimators": 25}),
    "conv_autoencoder": (10, {"latent": 4, "channels": 8, "epochs": 3, "batch_size": 64}),
    "lstm_autoencoder": (10, {"latent": 4, "channels": 8, "epochs": 2, "batch_size": 64}),
}


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return simulate_dataset(
        seed=3, normal_points=1500, experiment_points=500, experiments_per_fault=1
    )


def fit_tiny(kind: str, dataset: Dataset, **kwargs) -> AnomalyPipeline:
    window, params = TINY_PARAMS[kind]
    detector = build_detector(kind, window, 42, dict(params))
    return AnomalyPipeline.fit(detector, [s.values for s in dataset.normal], **kwargs)


@pytest.fixture(scope="session")
def pipelines(dataset: Dataset) -> dict[str, AnomalyPipeline]:
    return {kind: fit_tiny(kind, dataset) for kind in TINY_PARAMS}


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory: pytest.TempPathFactory, pipelines) -> Path:
    directory = tmp_path_factory.mktemp("models")
    for kind, pipeline in pipelines.items():
        save_bundle(
            pipeline,
            directory,
            f"sim-{kind.replace('_', '-')}",
            metadata={"dataset": "simulator", "description": f"tiny {kind}"},
        )
    return directory


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "environment": "test",
        "data_dir": tmp_path / "data",
        "runs_dir": tmp_path / "runs",
        "models_dir": tmp_path / "models",
        "leaderboard_file": tmp_path / "leaderboard.json",
        "log_json": False,
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


def strong_fault_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    mask = np.isfinite(scores)
    return float(roc_auc_score(labels[mask], scores[mask]))
