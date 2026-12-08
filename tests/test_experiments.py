from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from iad.bundle import load_bundle
from iad.experiments import (
    ExperimentConfig,
    leaderboard,
    load_dataset,
    load_runs,
    render_report,
    run_experiment,
    write_report,
)

SMALL_SIM = {"seed": 3, "normal_points": 1500, "experiment_points": 500, "experiments_per_fault": 1}


def config(**overrides: Any) -> ExperimentConfig:
    values: dict[str, Any] = {
        "name": "sim-zscore",
        "dataset": "simulator",
        "model": {"kind": "zscore", "window": 10},
        "simulator": SMALL_SIM,
        "train_points": 150,
    }
    values.update(overrides)
    return ExperimentConfig.model_validate(values)


@pytest.fixture(scope="module")
def runs_dir(tmp_path_factory: pytest.TempPathFactory, dataset) -> Path:
    root = tmp_path_factory.mktemp("exp")
    configs = [
        config(name="sim-global", export_bundle=True, description="global z-score"),
        config(
            name="sim-pooled",
            protocol="pooled",
            export_bundle=True,
            preprocessing={
                "detrend_sensors": ["temperature"],
                "detrend_window": 60,
                "baseline_points": 200,
            },
        ),
        config(
            name="sim-pe",
            protocol="per_experiment",
            model={"kind": "isolation_forest", "window": 10, "params": {"n_estimators": 20}},
        ),
    ]
    for c in configs:
        run_experiment(
            c,
            data_dir=root / "data",
            runs_dir=root / "runs",
            models_dir=root / "models",
            dataset=dataset,
        )
    return root


def metrics(runs_dir: Path, name: str) -> dict[str, Any]:
    return json.loads((runs_dir / "runs" / name / "metrics.json").read_text())


def test_global_protocol_evaluates_every_experiment(runs_dir: Path, dataset):
    run = metrics(runs_dir, "sim-global")
    m = run["metrics"]
    assert m["segments"] == len(dataset.experiments)
    assert m["points"] == sum(len(s.frame) - 9 for s in dataset.experiments)  # w-1 unscored
    assert m["roc_auc"] > 0.7
    assert 0 <= m["far"] < 0.2
    assert run["oracle_best_f1"]["f1"] >= m["f1"]
    assert set(run["per_group"]) == {s.group for s in dataset.experiments}
    assert run["bundle"] == "sim-global"
    assert run["environment"]["torch"]
    saved = yaml.safe_load((runs_dir / "runs" / "sim-global" / "config.yaml").read_text())
    assert saved["description"] == "global z-score"


def test_pooled_protocol_skips_training_heads_and_exports(runs_dir: Path, dataset):
    m = metrics(runs_dir, "sim-pooled")["metrics"]
    # offset = max(train_points=150, baseline_points=200): only unseen points are evaluated
    assert m["points"] == sum(len(s.frame) - 200 for s in dataset.experiments)
    pipeline, manifest = load_bundle(runs_dir / "models" / "sim-pooled")
    assert pipeline.baseline_points == 200
    assert manifest["metadata"]["protocol"] == "pooled"
    assert set(manifest["metadata"]["evaluation"]) == {"f1", "far", "mar", "roc_auc"}


def test_per_experiment_protocol_fits_one_model_per_recording(runs_dir: Path, dataset):
    run = metrics(runs_dir, "sim-pe")
    assert run["training"]["models_fitted"] == len(dataset.experiments)
    assert run["training"]["train_heads_with_labelled_anomalies"] == sum(
        int(s.head(150).labels.any()) for s in dataset.experiments
    )
    assert run["metrics"]["points"] == sum(len(s.frame) - 150 for s in dataset.experiments)
    assert run["oracle_best_f1"] is None
    assert run["bundle"] is None
    assert not (runs_dir / "models" / "sim-pe").exists()


def test_reports_render_every_run(runs_dir: Path, tmp_path: Path):
    runs = load_runs(runs_dir / "runs")
    assert [r["name"] for r in runs] == ["sim-global", "sim-pe", "sim-pooled"]
    rows = leaderboard(runs)
    assert {r["protocol"] for r in rows} == {"global", "pooled", "per_experiment"}
    text = render_report(runs)
    for heading in ("Simulator: Global", "Simulator: Pooled", "Simulator: Per-experiment"):
        assert heading in text
    assert "`sim-pooled`" in text
    assert "Environment" in text
    md, js = tmp_path / "out" / "report.md", tmp_path / "out" / "board.json"
    assert write_report(runs_dir / "runs", md, js) == 3
    assert md.read_text().startswith("# Experiments")
    assert len(json.loads(js.read_text())) == 3
    assert load_runs(tmp_path / "missing") == []
    assert "Environment" not in render_report([])


def test_config_validation(tmp_path: Path):
    with pytest.raises(ValidationError, match="export_bundle needs a single model"):
        config(protocol="per_experiment", export_bundle=True)
    with pytest.raises(ValidationError, match="bundle names"):
        config(name="Bad Name")
    with pytest.raises(ValidationError, match="Extra inputs"):
        config(unexpected=True)
    with pytest.raises(ValidationError):
        config(threshold={"quantile": 1.0})
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config().model_dump(mode="json")))
    assert ExperimentConfig.from_yaml(path) == config()


def test_simulator_dataset_comes_from_config(tmp_path: Path):
    data = load_dataset(config(), tmp_path)
    assert data.name == "simulator"
    assert len(data.normal[0].frame) == 1500
    with pytest.raises(FileNotFoundError):
        load_dataset(config(dataset="skab"), tmp_path)


@pytest.mark.parametrize("path", sorted(Path("configs").rglob("*.yaml")), ids=str)
def test_shipped_configs_are_valid(path: Path):
    parsed = ExperimentConfig.from_yaml(path)
    assert parsed.name == path.stem or "deploy" in path.parts
