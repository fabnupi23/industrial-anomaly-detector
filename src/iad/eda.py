"""Exploratory data analysis as code: statistics and figures regenerated from the data.

``iad eda --dataset skab`` writes ``docs/eda/README.md`` and PNG figures. Every number in the
report is computed here, so the analysis can be reproduced and reviewed like any other code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iad.data.schema import LABEL, SENSOR_INFO, SENSORS, Dataset

NORMAL_COLOR = "#257de0"
ANOMALY_COLOR = "#dc3c3d"
INK = "#1f2933"
MUTED = "#6b7785"


def _style(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c7ccd1")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#e6e9ec", linewidth=0.8)
    ax.set_axisbelow(True)


def summarize(dataset: Dataset) -> dict[str, Any]:
    experiments = pd.concat(
        [s.frame.assign(group=s.group, experiment=s.name) for s in dataset.experiments]
    )
    normal_ref = pd.concat([s.frame for s in dataset.normal])
    groups = (
        experiments.groupby("group")
        .agg(
            experiments=("experiment", "nunique"),
            points=(LABEL, "size"),
            anomalous=(LABEL, "sum"),
        )
        .assign(anomaly_ratio=lambda d: d["anomalous"] / d["points"])
    )
    exp_normal = experiments[experiments[LABEL] == 0][list(SENSORS)]
    exp_anomalous = experiments[experiments[LABEL] == 1][list(SENSORS)]
    ref = normal_ref[list(SENSORS)]
    # Standardised mean difference: how far each population sits from the fault-free
    # reference, in reference standard deviations.
    ref_std = ref.std().replace(0, np.nan)
    drift = ((exp_normal.mean() - ref.mean()) / ref_std).rename("normal_vs_reference")
    shift = ((exp_anomalous.mean() - exp_normal.mean()) / exp_normal.std()).rename(
        "anomalous_vs_normal"
    )
    durations = [
        int(end - start + 1)
        for s in dataset.experiments
        for start, end in _label_runs(s.frame[LABEL].to_numpy())
    ]
    return {
        "reference_points": len(ref),
        "experiment_points": len(experiments),
        "experiments": len(dataset.experiments),
        "anomaly_ratio": float(experiments[LABEL].mean()),
        "groups": groups,
        "stats": pd.DataFrame(
            {
                "reference_mean": ref.mean(),
                "reference_std": ref.std(),
                "experiments_normal_mean": exp_normal.mean(),
                "experiments_anomalous_mean": exp_anomalous.mean(),
            }
        ),
        "drift": drift,
        "shift": shift,
        "correlation": ref.corr(),
        "event_durations": durations,
        "experiments_frame": experiments,
        "reference_frame": ref,
    }


def _label_runs(labels: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[0], labels.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2] - 1, strict=True))


def _plot_example(dataset: Dataset, path: Path) -> str:
    segment = max(dataset.experiments, key=lambda s: int(s.labels.sum()))
    frame = segment.frame
    fig, axes = plt.subplots(len(SENSORS), 1, figsize=(11, 12), sharex=True)
    t = np.arange(len(frame))
    for ax, sensor in zip(axes, SENSORS, strict=True):
        ax.plot(t, frame[sensor], color=NORMAL_COLOR, linewidth=0.9)
        for start, end in _label_runs(segment.labels):
            ax.axvspan(start, end, color=ANOMALY_COLOR, alpha=0.12, linewidth=0)
        name, unit = SENSOR_INFO[sensor]
        ax.set_ylabel(
            f"{name}\n({unit})", fontsize=7.5, color=INK, rotation=0, ha="right", va="center"
        )
        _style(ax)
    axes[-1].set_xlabel("Seconds since the start of the recording", fontsize=8, color=MUTED)
    fig.suptitle(
        f"Experiment {segment.name}: shaded band = labelled anomaly",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return segment.name


def _plot_distributions(summary: dict[str, Any], path: Path) -> None:
    frame = summary["experiments_frame"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.5))
    for ax, sensor in zip(axes.ravel(), SENSORS, strict=True):
        normal = frame.loc[frame[LABEL] == 0, sensor]
        anomalous = frame.loc[frame[LABEL] == 1, sensor]
        lo, hi = np.percentile(frame[sensor], [0.5, 99.5])
        bins = np.linspace(lo, hi, 40)
        ax.hist(normal, bins=bins, density=True, color=NORMAL_COLOR, alpha=0.55, label="Normal")
        ax.hist(
            anomalous, bins=bins, density=True, color=ANOMALY_COLOR, alpha=0.55, label="Anomalous"
        )
        ax.set_title(SENSOR_INFO[sensor][0], fontsize=8.5, color=INK)
        ax.set_yticks([])
        _style(ax)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(
        "Sensor distributions in labelled experiments", fontsize=10, color=INK, x=0.01, ha="left"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_correlation(summary: dict[str, Any], path: Path) -> None:
    corr = summary["correlation"]
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    image = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(SENSORS)), SENSORS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(SENSORS)), SENSORS, fontsize=8)
    for i in range(len(SENSORS)):
        for j in range(len(SENSORS)):
            value = corr.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(value) > 0.6 else INK,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(
        "Correlation between sensors (fault-free reference)", fontsize=10, color=INK, loc="left"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_drift(summary: dict[str, Any], path: Path) -> None:
    drift = summary["drift"]
    shift = summary["shift"]
    y = np.arange(len(SENSORS))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(
        y - 0.2,
        drift.to_numpy(),
        height=0.38,
        color="#8a94a0",
        label="Normal points in experiments vs fault-free reference",
    )
    ax.barh(
        y + 0.2,
        shift.to_numpy(),
        height=0.38,
        color=ANOMALY_COLOR,
        label="Anomalous vs normal points (same experiments)",
    )
    ax.set_yticks(y, [SENSOR_INFO[s][0] for s in SENSORS], fontsize=8)
    ax.axvline(0, color="#c7ccd1", linewidth=1)
    ax.set_xlabel("Standardised mean difference (in standard deviations)", fontsize=8, color=MUTED)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    _style(ax)
    ax.grid(axis="x", color="#e6e9ec", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "Drift between recordings vs. the fault signal", fontsize=10, color=INK, loc="left"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _md_table(frame: pd.DataFrame, digits: int = 3) -> str:
    cols = [str(frame.index.name or "")] + [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" + "---:|" * len(frame.columns)]
    for idx in frame.index:  # cell by cell: iterrows() would upcast integer counts to float
        values = [frame.at[idx, c] for c in frame.columns]
        cells = [
            f"{v:.{digits}f}" if isinstance(v, float | np.floating) else str(v) for v in values
        ]
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_eda(dataset: Dataset, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(dataset)
    example = _plot_example(dataset, out_dir / "example-experiment.png")
    _plot_distributions(summary, out_dir / "distributions.png")
    _plot_correlation(summary, out_dir / "correlation.png")
    _plot_drift(summary, out_dir / "drift.png")

    groups = summary["groups"].copy()
    groups.index.name = "Group"
    stats = summary["stats"].copy()
    stats.index.name = "Sensor"
    durations = np.asarray(summary["event_durations"])
    drift = summary["drift"].abs().sort_values(ascending=False)
    shift = summary["shift"].abs().sort_values(ascending=False)
    report = [
        f"# Exploratory data analysis: {dataset.name}",
        "",
        "<!-- Generated by `iad eda`. Do not edit by hand. -->",
        "",
        "## Overview",
        "",
        f"- Fault-free reference: **{summary['reference_points']:,}** points.",
        f"- Labelled experiments: **{summary['experiments']}** recordings, "
        f"**{summary['experiment_points']:,}** points, "
        f"**{summary['anomaly_ratio']:.1%}** of them labelled anomalous.",
        f"- Anomaly events: {len(durations)}; duration median **{np.median(durations):.0f} s** "
        f"(min {durations.min()} s, max {durations.max()} s)."
        if durations.size
        else "- No anomaly events.",
        "",
        _md_table(groups),
        "",
        "## Signals",
        "",
        "![Example experiment](example-experiment.png)",
        "",
        f"*{example}*, the experiment with the longest labelled anomaly. Faults change several",
        "sensors at once and develop over tens of seconds, which motivates window-based models",
        "over single-reading thresholds.",
        "",
        "![Distributions](distributions.png)",
        "",
        _md_table(stats),
        "",
        "## Correlation",
        "",
        "![Correlation](correlation.png)",
        "",
        "## Drift between recordings",
        "",
        "![Drift](drift.png)",
        "",
        "Grey bars compare the *normal* points of the labelled experiments with the separate",
        "fault-free recording; red bars compare anomalous with normal points inside the same",
        "experiments. Largest drift: "
        + ", ".join(f"`{s}` ({summary['drift'][s]:+.2f} sd)" for s in drift.index[:3])
        + ". Largest fault signal: "
        + ", ".join(f"`{s}` ({summary['shift'][s]:+.2f} sd)" for s in shift.index[:3])
        + ".",
        "",
        "When drift between recordings is comparable to the fault signal, a model trained once",
        "on the fault-free recording (the *global* protocol) sees normal operation on other days",
        "as anomalous. That is why the experiments also report the SKAB *per-experiment*",
        "protocol, which fits on the start of each recording.",
        "",
    ]
    path = out_dir / "README.md"
    path.write_text("\n".join(report), encoding="utf-8")
    return path
