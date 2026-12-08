"""Industrial Anomaly Detector dashboard (run with ``iad dashboard``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from iad import __version__
from iad.config import Settings
from iad.dashboard import charts, services
from iad.data.schema import LABEL, SENSOR_INFO, SENSORS, Dataset, SchemaError
from iad.evaluation import aggregate, evaluate_segment

PAGES = ("Overview", "Explore data", "Experiments", "Detection explorer", "Score your data")
KIND_LABEL = {
    "zscore": "Z-score baseline",
    "isolation_forest": "Isolation Forest",
    "conv_autoencoder": "Conv1D autoencoder",
    "lstm_autoencoder": "LSTM autoencoder",
}


@st.cache_resource(show_spinner=False)
def _settings() -> Settings:
    return Settings()


@st.cache_data(show_spinner="Loading dataset…")
def _dataset(name: str, data_dir: str) -> Dataset:
    return services.get_dataset(name, Path(data_dir))


@st.cache_resource(show_spinner="Loading models…")
def _models(models_dir: str) -> tuple[dict[str, services.LocalModel], list[str]]:
    return services.load_models(_settings())


@st.cache_data(show_spinner="Scoring…")
def _scores(
    model: str, dataset: str, experiment: str, models_dir: str, data_dir: str
) -> np.ndarray:
    local, _ = _models(models_dir)
    segment = _dataset(dataset, data_dir).experiment(experiment)
    return local[model].pipeline.score(segment.values)


def _fmt(value: Any, digits: int = 3) -> str:
    return (
        "–"
        if value is None or (isinstance(value, float) and np.isnan(value))
        else f"{value:.{digits}f}"
    )


# ----------------------------------------------------------------------------- pages


def page_overview(settings: Settings) -> None:
    st.title("Industrial Anomaly Detector")
    st.caption(f"v{__version__} · anomaly detection for industrial IoT sensor streams")
    models, failed = _models(str(settings.models_dir))
    board, _, source = services.get_leaderboard(settings)
    datasets = services.available_datasets(settings)
    c1, c2, c3 = st.columns(3)
    c1.metric("Datasets available", len(datasets), help=", ".join(datasets))
    c2.metric("Deployed models", len(models))
    c3.metric("Experiment runs", len(board))
    if failed:
        st.error(f"Rejected bundles (checksum or signature): {', '.join(failed)}")
    st.markdown(
        """
**What this does.** Eight sensors on a pump loop (vibration, motor current, pressure,
temperatures, voltage and flow) are scored second by second. Each model looks at a sliding
window of recent readings and outputs an anomaly score; a threshold calibrated on normal
operation turns scores into alarms.

**Models.** A z-score baseline, Isolation Forest on window features, and two PyTorch
autoencoders (1-D convolutional and LSTM) whose reconstruction error is the score.

**Data.** [SKAB](https://github.com/waico/SKAB), a public benchmark recorded on a real
water-circulation testbed with 34 labelled fault experiments, and a built-in simulator of the
same plant for demos and tests.
"""
    )
    if "skab" not in datasets:
        st.info("SKAB is not downloaded yet: run `iad data download` to explore the real data.")
    if models:
        st.subheader("Deployed models")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "model": name,
                        "type": KIND_LABEL.get(m.manifest["kind"], m.manifest["kind"]),
                        "trained on": m.manifest.get("metadata", {}).get("dataset", "–"),
                        "window (s)": m.pipeline.window,
                        "threshold": m.pipeline.threshold,
                        "signed": "signature" in m.manifest,
                    }
                    for name, m in sorted(models.items())
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No model bundles found. Train some with `iad train configs/deploy/simulator`.")
    st.caption(f"Experiment results source: {source}")


def page_explore(settings: Settings) -> None:
    st.title("Explore data")
    datasets = services.available_datasets(settings)
    col1, col2 = st.columns([1, 2])
    dataset_name = col1.selectbox("Dataset", datasets, key="explore_dataset")
    data = _dataset(dataset_name, str(settings.data_dir))
    names = [s.name for s in data.experiments]
    experiment = col2.selectbox("Recording", names, key="explore_experiment")
    segment = data.experiment(experiment)
    frame = segment.frame
    labels = segment.labels
    c1, c2, c3 = st.columns(3)
    c1.metric("Points (1 Hz)", f"{len(frame):,}")
    c2.metric("Labelled anomalous", f"{labels.mean():.1%}")
    c3.metric("Fault group", segment.group)
    chosen = st.multiselect(
        "Sensors",
        list(SENSORS),
        default=["accel1_rms", "current", "pressure", "flow_rate"],
        format_func=lambda s: SENSOR_INFO[s][0],
        key="explore_sensors",
    )
    if chosen:
        st.plotly_chart(charts.sensors_figure(frame, chosen), width="stretch")
        st.caption("Red bands mark labelled anomalies.")
    st.subheader("Normal vs. anomalous readings")
    sensor = st.selectbox(
        "Sensor", list(SENSORS), format_func=lambda s: SENSOR_INFO[s][0], key="explore_dist_sensor"
    )
    all_frames = pd.concat([s.frame for s in data.experiments])
    st.plotly_chart(charts.distribution_figure(all_frames, sensor), width="stretch")
    summary = all_frames.groupby(LABEL)[list(SENSORS)].mean().T
    summary.columns = ["normal mean" if int(c) == 0 else "anomalous mean" for c in summary.columns]
    st.dataframe(summary, width="stretch")


def page_experiments(settings: Settings) -> None:
    st.title("Experiments")
    board, runs_, source = services.get_leaderboard(settings)
    if board.empty:
        st.info("No experiment results yet. Run `iad experiment run configs/experiments`.")
        return
    st.caption(
        "Thresholds are calibrated on normal data only. FAR = false alarm rate, "
        f"MAR = missed alarm rate. Source: {source}."
    )
    c1, c2 = st.columns(2)
    dataset = c1.selectbox("Dataset", sorted(board["dataset"].unique()), key="exp_dataset")
    protocols = sorted(board.loc[board["dataset"] == dataset, "protocol"].unique())
    protocol = c2.selectbox("Protocol", protocols, key="exp_protocol")
    view = board[(board["dataset"] == dataset) & (board["protocol"] == protocol)].copy()
    st.plotly_chart(charts.metrics_bar(view, "f1", "F1 score (higher is better)"), width="stretch")
    columns = [
        "name",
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
        "oracle_f1",
    ]
    st.dataframe(view[[c for c in columns if c in view.columns]], hide_index=True, width="stretch")
    details = {r["name"]: r for r in runs_}
    if details:
        name = st.selectbox("Run details", view["name"].tolist(), key="exp_run")
        run = details.get(name)
        if run:
            st.subheader("By fault group")
            st.dataframe(
                pd.DataFrame(run["per_group"]).T[["segments", "f1", "far", "mar", "event_recall"]],
                width="stretch",
            )
            history = run.get("training", {}).get("report", {}).get("history")
            if history:
                st.subheader("Training curve")
                st.plotly_chart(charts.history_figure(history), width="stretch")


def page_detection(settings: Settings) -> None:
    st.title("Detection explorer")
    models, _ = _models(str(settings.models_dir))
    if not models:
        st.info("No model bundles found. Train some with `iad train configs/deploy/simulator`.")
        return
    c1, c2, c3 = st.columns(3)
    model_name = c1.selectbox("Model", sorted(models), key="det_model")
    model = models[model_name]
    datasets = services.available_datasets(settings)
    trained_on = model.manifest.get("metadata", {}).get("dataset")
    default = datasets.index(trained_on) if trained_on in datasets else 0
    dataset_name = c2.selectbox("Dataset", datasets, index=default, key="det_dataset")
    data = _dataset(dataset_name, str(settings.data_dir))
    experiment = c3.selectbox("Recording", [s.name for s in data.experiments], key="det_experiment")
    segment = data.experiment(experiment)
    scores = _scores(
        model_name, dataset_name, experiment, str(settings.models_dir), str(settings.data_dir)
    )
    threshold = model.pipeline.threshold
    flags = model.pipeline.flag(scores)
    sensor = st.selectbox(
        "Sensor shown",
        list(SENSORS),
        index=SENSORS.index("pressure"),
        format_func=lambda s: SENSOR_INFO[s][0],
        key="det_sensor",
    )
    st.plotly_chart(
        charts.detection_figure(segment.frame, sensor, scores, flags, threshold), width="stretch"
    )
    start = model.pipeline.baseline_points or 0  # the baseline period is never scored
    result = aggregate(
        [evaluate_segment(segment.name, scores[start:], segment.labels[start:], threshold)]
    )
    if start:
        st.caption(f"Metrics exclude the first {start} s, the stream's baseline period.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("F1", _fmt(result["f1"]))
    m2.metric("Precision", _fmt(result["precision"]))
    m3.metric("Recall", _fmt(result["recall"]))
    delay = result["median_detection_delay_s"]
    m4.metric("Detection delay", "–" if delay is None else f"{delay:.0f} s")
    st.subheader("Alarm events")
    events = services.events_table(segment.frame.index, scores, flags)
    if events.empty:
        st.write("No alarms raised on this recording.")
    else:
        st.dataframe(events, hide_index=True, width="stretch")


def page_score(settings: Settings) -> None:
    st.title("Score your data")
    st.markdown(
        "Upload a CSV with a `timestamp` column and the eight sensor columns (SKAB files work "
        "as they are). Scoring uses the API when `IAD_API_URL` is configured, otherwise the "
        "local model bundles."
    )
    use_api = bool(settings.api_url)
    if use_api:
        try:
            names = services.list_api_models(settings)
        except Exception as exc:
            st.error(f"Cannot reach the scoring API: {exc}")
            return
    else:
        local, _ = _models(str(settings.models_dir))
        names = sorted(local)
    if not names:
        st.info("No models available.")
        return
    model_name = st.selectbox("Model", names, key="score_model")
    upload = st.file_uploader("Sensor CSV", type=["csv"], key="score_upload")
    if upload is None:
        return
    try:
        frame = services.parse_upload(upload.getvalue(), settings.max_rows)
    except (SchemaError, ValueError, UnicodeDecodeError) as exc:
        st.error(f"Invalid file: {exc}")
        return
    try:
        scores, flags, threshold = services.score_frame(
            settings, model_name, frame, None if use_api else local[model_name].pipeline
        )
    except Exception as exc:
        st.error(f"Scoring failed: {exc}")
        return
    st.success(f"{int(flags.sum())} of {len(frame)} readings flagged as anomalous.")
    st.plotly_chart(
        charts.detection_figure(frame, "pressure", scores, flags, threshold), width="stretch"
    )
    out = frame.assign(score=scores, is_anomaly=flags)
    st.download_button(
        "Download scored CSV", out.to_csv().encode(), file_name="scored.csv", mime="text/csv"
    )


def main() -> None:
    st.set_page_config(page_title="Industrial Anomaly Detector", page_icon="📈", layout="wide")
    settings = _settings()
    # Pages are deep-linkable: ?page=Detection+explorer
    requested = st.query_params.get("page")
    index = PAGES.index(requested) if requested in PAGES else 0
    page = st.sidebar.radio("Navigate", PAGES, index=index, key="page")
    st.query_params["page"] = page
    st.sidebar.caption("SKAB data: GPL-3.0, downloaded on demand, not redistributed.")
    {
        "Overview": page_overview,
        "Explore data": page_explore,
        "Experiments": page_experiments,
        "Detection explorer": page_detection,
        "Score your data": page_score,
    }[page](settings)


main()
