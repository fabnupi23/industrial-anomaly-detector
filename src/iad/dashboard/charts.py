"""Plotly figures with one consistent visual language.

Colour is reserved for meaning: sensor values and scores are blue, the decision threshold is a
neutral dashed line, and red always means *anomalous* (labelled bands, flagged points). Red is
always paired with a text label or legend entry, never used alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from iad.data.schema import LABEL, SENSOR_INFO
from iad.evaluation import runs

SERIES = "#257de0"
SECOND = "#f47230"
THRESHOLD = "#6b7785"
ANOMALY = "#dc3c3d"
GRID = "#e6e9ec"
FONT = {"family": "Inter, Segoe UI, sans-serif", "size": 12, "color": "#1f2933"}


def _layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=FONT,
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "bgcolor": "rgba(0,0,0,0)",
        },
    )
    fig.update_xaxes(showgrid=False, linecolor="#c7ccd1")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#c7ccd1")
    return fig


def _shade(fig: go.Figure, index: pd.Index, labels: np.ndarray, rows: int) -> None:
    for start, end in runs(labels.astype(bool)):
        for row in range(1, rows + 1):
            fig.add_vrect(
                x0=index[start],
                x1=index[end],
                fillcolor=ANOMALY,
                opacity=0.10,
                line_width=0,
                row=row,
                col=1,
            )


def sensors_figure(frame: pd.DataFrame, sensors: list[str]) -> go.Figure:
    fig = make_subplots(
        rows=len(sensors),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        subplot_titles=[f"{SENSOR_INFO[s][0]} ({SENSOR_INFO[s][1]})" for s in sensors],
    )
    for i, sensor in enumerate(sensors, start=1):
        fig.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[sensor],
                name=sensor,
                mode="lines",
                line={"color": SERIES, "width": 1.3},
                showlegend=False,
            ),
            row=i,
            col=1,
        )
    if LABEL in frame.columns:
        _shade(fig, frame.index, frame[LABEL].to_numpy(), len(sensors))
    fig.update_annotations(font_size=11, x=0, xanchor="left")
    return _layout(fig, 140 * len(sensors) + 40)


def detection_figure(
    frame: pd.DataFrame, sensor: str, scores: np.ndarray, flags: np.ndarray, threshold: float
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.45, 0.55],
        subplot_titles=[f"{SENSOR_INFO[sensor][0]} ({SENSOR_INFO[sensor][1]})", "Anomaly score"],
    )
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame[sensor],
            name=sensor,
            mode="lines",
            line={"color": SERIES, "width": 1.3},
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=scores,
            name="Score",
            mode="lines",
            line={"color": SERIES, "width": 1.5},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[frame.index[0], frame.index[-1]],
            y=[threshold, threshold],
            name="Threshold",
            mode="lines",
            line={"color": THRESHOLD, "width": 1.5, "dash": "dash"},
        ),
        row=2,
        col=1,
    )
    flagged = np.flatnonzero(flags)
    fig.add_trace(
        go.Scatter(
            x=frame.index[flagged],
            y=scores[flagged],
            name="Flagged as anomalous",
            mode="markers",
            marker={"color": ANOMALY, "size": 5, "symbol": "x"},
        ),
        row=2,
        col=1,
    )
    if LABEL in frame.columns and frame[LABEL].any():
        _shade(fig, frame.index, frame[LABEL].to_numpy(), 2)
        fig.add_trace(  # legend entry for the shaded bands
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name="Labelled anomaly (shaded)",
                marker={"color": ANOMALY, "size": 10, "symbol": "square", "opacity": 0.3},
            ),
        )
    fig.update_annotations(font_size=11, x=0, xanchor="left")
    return _layout(fig, 520)


def metrics_bar(frame: pd.DataFrame, metric: str, title: str) -> go.Figure:
    data = frame.sort_values(metric, ascending=True)
    fig = go.Figure(
        go.Bar(
            x=data[metric],
            y=data["name"],
            orientation="h",
            marker_color=SERIES,
            text=[f"{v:.3f}" if pd.notna(v) else "–" for v in data[metric]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(title={"text": title, "x": 0, "font": {"size": 13}})
    fig.update_xaxes(range=[0, 1.1])
    return _layout(fig, 60 + 34 * len(data))


def history_figure(history: list[dict[str, float]]) -> go.Figure:
    epochs = [h["epoch"] for h in history]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h["train_loss"] for h in history],
            name="Training loss",
            mode="lines+markers",
            line={"color": SERIES, "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h["val_loss"] for h in history],
            name="Validation loss",
            mode="lines+markers",
            line={"color": SECOND, "width": 2},
        )
    )
    fig.update_xaxes(title="Epoch")
    fig.update_yaxes(title="Reconstruction MSE")
    return _layout(fig, 320)


def distribution_figure(frame: pd.DataFrame, sensor: str) -> go.Figure:
    fig = go.Figure()
    normal = frame.loc[frame[LABEL] == 0, sensor] if LABEL in frame.columns else frame[sensor]
    fig.add_trace(
        go.Histogram(
            x=normal,
            name="Normal",
            marker_color=SERIES,
            opacity=0.6,
            histnorm="probability density",
            nbinsx=50,
            bingroup=1,  # identical bin edges for both classes
        )
    )
    if LABEL in frame.columns and frame[LABEL].any():
        fig.add_trace(
            go.Histogram(
                x=frame.loc[frame[LABEL] == 1, sensor],
                name="Anomalous",
                marker_color=ANOMALY,
                opacity=0.6,
                histnorm="probability density",
                nbinsx=50,
                bingroup=1,  # identical bin edges for both classes
            )
        )
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(title="Density")
    fig.update_xaxes(title=f"{SENSOR_INFO[sensor][0]} ({SENSOR_INFO[sensor][1]})")
    return _layout(fig, 300)
