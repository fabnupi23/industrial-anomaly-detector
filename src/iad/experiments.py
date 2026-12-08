"""Reproducible experiments: a YAML config in, a run directory with metrics out.

Three evaluation protocols:

* ``global``: one model fitted on the fault-free recording(s) and evaluated on every
  labelled experiment: train once on healthy operation, then watch the plant. On SKAB this
  exposes drift between recording days (see docs/eda).
* ``pooled``: one deployable model fitted on normal data from every recording day (the
  fault-free run plus the first ``train_points`` of each experiment) and evaluated on the
  unseen remainder of each experiment.
* ``per_experiment``: the SKAB benchmark protocol. A model per experiment, fitted on its first
  ``train_points`` points (assumed normal) and evaluated on the rest; comparable with the
  published SKAB leaderboard, but not a single deployable model.

Each run writes ``runs/<name>/config.yaml`` and ``runs/<name>/metrics.json``;
:func:`write_report` turns all runs into ``docs/experiments.md``.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import sklearn
import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from iad import __version__
from iad.bundle import BundleError, save_bundle, validate_name
from iad.data.preprocessing import Detrend
from iad.data.schema import Dataset
from iad.data.simulator import simulate_dataset
from iad.data.skab import load_skab
from iad.evaluation import SegmentResult, aggregate, evaluate_segment
from iad.models import build_detector
from iad.pipeline import AnomalyPipeline
from iad.thresholds import best_f1_threshold

logger = logging.getLogger(__name__)


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str
    window: int = Field(default=30, ge=1, le=600)
    params: dict[str, Any] = Field(default_factory=dict)


class ThresholdConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quantile: float = Field(default=0.99, ge=0.5, lt=1.0)
    calibration_fraction: float = Field(default=0.2, ge=0.05, le=0.5)


class PreprocessingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detrend_sensors: list[str] = Field(default_factory=list)
    detrend_window: int = Field(default=120, ge=2, le=3600)
    baseline_points: int | None = Field(
        default=None, ge=2, description="standardise each stream with its own first N points"
    )


class SimulatorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = 7
    normal_points: int = Field(default=6000, ge=200)
    experiment_points: int = Field(default=1200, ge=200)
    experiments_per_fault: int = Field(default=2, ge=1, le=20)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    dataset: Literal["skab", "simulator"]
    protocol: Literal["global", "pooled", "per_experiment"] = "global"
    train_points: int = Field(default=400, ge=50, description="pooled and per_experiment protocols")
    model: ModelConfig
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    seed: int = 42
    export_bundle: bool = Field(default=False, description="global or pooled protocol")
    simulator: SimulatorConfig = Field(default_factory=SimulatorConfig)

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        try:
            return validate_name(value)
        except BundleError as exc:  # surfaced as a normal validation error
            raise ValueError(str(exc)) from exc

    def model_post_init(self, context: Any) -> None:
        if self.export_bundle and self.protocol == "per_experiment":
            raise ValueError("export_bundle needs a single model (global or pooled protocol)")

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_dataset(config: ExperimentConfig, data_dir: Path) -> Dataset:
    if config.dataset == "skab":
        return load_skab(data_dir)
    return simulate_dataset(**config.simulator.model_dump())


def _fit(config: ExperimentConfig, normal: list[np.ndarray]) -> AnomalyPipeline:
    detector = build_detector(
        config.model.kind, config.model.window, config.seed, dict(config.model.params)
    )
    return AnomalyPipeline.fit(
        detector,
        normal,
        calibration_fraction=config.threshold.calibration_fraction,
        quantile=config.threshold.quantile,
        detrend=Detrend(
            tuple(config.preprocessing.detrend_sensors), config.preprocessing.detrend_window
        ),
        baseline_points=config.preprocessing.baseline_points,
    )


Progress = Callable[[str], None]


def run_experiment(
    config: ExperimentConfig,
    *,
    data_dir: Path,
    runs_dir: Path,
    models_dir: Path,
    signing_key: str | None = None,
    dataset: Dataset | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    note = progress or (lambda _: None)
    started = time.perf_counter()
    data = dataset if dataset is not None else load_dataset(config, data_dir)
    results: list[SegmentResult] = []
    training: dict[str, Any] = {}
    oracle: dict[str, Any] | None = None
    thresholds: list[float] = []
    bundle_path: Path | None = None

    if config.protocol in ("global", "pooled"):
        normal = [s.values for s in data.normal]
        offset = 0
        if config.protocol == "pooled":
            # Normal operation from every recording day: the fault-free run plus the start
            # of each experiment. Evaluation then uses only the unseen rest of each one.
            normal += [s.head(config.train_points).values for s in data.experiments]
            offset = config.train_points
        # Points inside a stream's baseline period are never evaluated (nor flagged).
        offset = max(offset, config.preprocessing.baseline_points or 0)
        note(f"fitting {config.model.kind} on {len(normal)} normal segment(s)")
        pipeline = _fit(config, normal)
        training = pipeline.training
        thresholds.append(pipeline.threshold)
        for segment in data.experiments:
            results.append(
                evaluate_segment(
                    segment.name,
                    pipeline.score(segment.values)[offset:],
                    segment.labels[offset:],
                    pipeline.threshold,
                )
            )
        all_scores = np.concatenate([r.scores for r in results])
        all_labels = np.concatenate([r.labels for r in results])
        best_threshold, best_f1 = best_f1_threshold(all_scores, all_labels)
        oracle = {"threshold": best_threshold, "f1": best_f1}
        if config.export_bundle:
            evaluation = aggregate(results)
            bundle_path = save_bundle(
                pipeline,
                models_dir,
                config.name,
                metadata={
                    "dataset": config.dataset,
                    "protocol": config.protocol,
                    "description": config.description,
                    "evaluation": {k: evaluation[k] for k in ("f1", "far", "mar", "roc_auc")},
                },
                signing_key=signing_key,
            )
    else:
        fit_seconds: list[float] = []
        contaminated = 0
        for i, segment in enumerate(data.experiments, start=1):
            note(f"[{i}/{len(data.experiments)}] {segment.name}")
            head = segment.head(config.train_points)
            if head.labels.any():
                contaminated += 1
            pipeline = _fit(config, [head.values])
            fit_seconds.append(float(pipeline.training["fit_seconds"]))
            thresholds.append(pipeline.threshold)
            # Score the whole recording so the first evaluated points have full windows,
            # then evaluate only the points after the training head.
            scores = pipeline.score(segment.values)[config.train_points :]
            results.append(
                evaluate_segment(
                    segment.name,
                    scores,
                    segment.labels[config.train_points :],
                    pipeline.threshold,
                )
            )
        training = {
            "models_fitted": len(fit_seconds),
            "mean_fit_seconds": round(float(np.mean(fit_seconds)), 3) if fit_seconds else None,
            "train_heads_with_labelled_anomalies": contaminated,
        }

    groups: dict[str, list[SegmentResult]] = {}
    for segment, result in zip(data.experiments, results, strict=True):
        groups.setdefault(segment.group, []).append(result)

    summary: dict[str, Any] = {
        "name": config.name,
        "description": config.description,
        "dataset": config.dataset,
        "protocol": config.protocol,
        "kind": config.model.kind,
        "window": config.model.window,
        "params": config.model.params,
        "detrend": config.preprocessing.model_dump(),
        "threshold_quantile": config.threshold.quantile,
        "seed": config.seed,
        "metrics": aggregate(results),
        "oracle_best_f1": oracle,
        "thresholds": {"min": min(thresholds), "max": max(thresholds)} if thresholds else None,
        "per_group": {g: aggregate(rs) for g, rs in sorted(groups.items())},
        "per_segment": [r.summary() for r in results],
        "training": training,
        "bundle": bundle_path.name if bundle_path else None,
        "duration_s": round(time.perf_counter() - started, 2),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": {
            "iad": __version__,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(terse=True),
        },
    }
    run_dir = runs_dir / config.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "experiment_finished",
        extra={"experiment": config.name, "f1": summary["metrics"]["f1"]},
    )
    return summary


# ------------------------------------------------------------------------ reports

LEADERBOARD_FIELDS = (
    "name",
    "dataset",
    "protocol",
    "kind",
    "window",
    "f1",
    "precision",
    "recall",
    "far",
    "mar",
    "roc_auc",
    "pr_auc",
    "event_recall",
    "median_detection_delay_s",
    "false_alarms_per_hour",
    "oracle_f1",
)


def load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    runs = []
    for path in sorted(runs_dir.glob("*/metrics.json")):
        runs.append(json.loads(path.read_text(encoding="utf-8")))
    return runs


def leaderboard(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        m = run["metrics"]
        row = {
            "name": run["name"],
            "dataset": run["dataset"],
            "protocol": run["protocol"],
            "kind": run["kind"],
            "window": run["window"],
            **{k: m.get(k) for k in LEADERBOARD_FIELDS if k in m},
            "oracle_f1": (run.get("oracle_best_f1") or {}).get("f1"),
        }
        rows.append({k: row.get(k) for k in LEADERBOARD_FIELDS})
    return sorted(rows, key=lambda r: (r["dataset"], r["protocol"], -(r["f1"] or 0.0)))


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


KIND_LABEL = {
    "zscore": "Z-score baseline",
    "isolation_forest": "Isolation Forest",
    "conv_autoencoder": "Conv1D autoencoder",
    "lstm_autoencoder": "LSTM autoencoder",
}

PROTOCOL_LABEL = {
    "global": "Global: trained once on the fault-free recording",
    "pooled": "Pooled: one model trained on normal data from every recording day",
    "per_experiment": "Per-experiment (SKAB protocol): first 400 points of each experiment",
}


def render_report(runs: list[dict[str, Any]]) -> str:
    rows = leaderboard(runs)
    lines = [
        "# Experiments",
        "",
        "<!-- Generated by `iad report` from runs/*/metrics.json. Do not edit by hand. -->",
        "",
        "All numbers below come from real runs of the configurations in `configs/experiments/`.",
        "Thresholds are calibrated on normal data only (a quantile of calibration scores);",
        "*Oracle F1* is the best F1 any single threshold could reach on the test labels and is",
        "shown only as a ceiling, never used for decisions. Delays are in seconds (1 Hz data).",
        "",
    ]
    for (dataset, protocol), group in _grouped(rows).items():
        lines += [
            f"## {dataset.upper() if dataset == 'skab' else dataset.title()}: "
            f"{PROTOCOL_LABEL.get(protocol, protocol)}",
            "",
            "| Run | Model | Window | F1 | Precision | Recall | FAR | MAR | ROC-AUC | PR-AUC "
            "| Event recall | Median delay (s) | False alarms / h | Oracle F1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in group:
            lines.append(
                f"| `{r['name']}` | {KIND_LABEL.get(r['kind'], r['kind'])} | {r['window']} "
                f"| **{_fmt(r['f1'])}** "
                f"| {_fmt(r['precision'])} | {_fmt(r['recall'])} | {_fmt(r['far'])} "
                f"| {_fmt(r['mar'])} | {_fmt(r['roc_auc'])} | {_fmt(r['pr_auc'])} "
                f"| {_fmt(r['event_recall'])} | {_fmt(r['median_detection_delay_s'], 0)} "
                f"| {_fmt(r['false_alarms_per_hour'], 1)} | {_fmt(r['oracle_f1'])} |"
            )
        lines.append("")
    by_name = {run["name"]: run for run in runs}
    detail = [r for r in rows if r["dataset"] == "skab"]
    if detail:
        lines += ["## Results by fault group (SKAB)", ""]
        lines += [
            "F1 per group of experiments; `valve1`/`valve2` are valve closures, `other`",
            "covers cavitation, rotor imbalance, fluid leaks and similar faults.",
            "",
        ]
        groups = sorted({g for r in detail for g in by_name[r["name"]]["per_group"]})
        lines.append("| Run | " + " | ".join(groups) + " |")
        lines.append("|---|" + "---:|" * len(groups))
        for r in detail:
            per_group = by_name[r["name"]]["per_group"]
            cells = [_fmt(per_group.get(g, {}).get("f1")) for g in groups]
            lines.append(f"| {r['name']} | " + " | ".join(cells) + " |")
        lines.append("")
    if runs:
        env = runs[0]["environment"]
        lines += [
            "## Environment",
            "",
            f"iad {env['iad']}, Python {env['python']}, PyTorch {env['torch']}, "
            f"scikit-learn {env['scikit_learn']}, NumPy {env['numpy']} on {env['platform']} (CPU).",
            "",
        ]
    return "\n".join(lines)


def _grouped(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault((row["dataset"], row["protocol"]), []).append(row)
    return out


def write_report(runs_dir: Path, markdown: Path, leaderboard_json: Path) -> int:
    runs = load_runs(runs_dir)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(render_report(runs), encoding="utf-8")
    leaderboard_json.parent.mkdir(parents=True, exist_ok=True)
    leaderboard_json.write_text(json.dumps(leaderboard(runs), indent=2), encoding="utf-8")
    return len(runs)
