from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from iad.dashboard import charts, services
from iad.data.schema import LABEL, SENSORS, SchemaError
from tests.conftest import API_KEY, make_settings

APP = str(Path(__file__).resolve().parents[1] / "src" / "iad" / "dashboard" / "app.py")
CSV_HEADER = "timestamp," + ",".join(SENSORS)


def csv_rows(n: int, sep: str = ",") -> str:
    rows = [
        f"2026-01-01 00:{i // 60:02d}:{i % 60:02d}" + sep + sep.join(["1.0"] * 8) for i in range(n)
    ]
    return "\n".join([CSV_HEADER.replace(",", sep), *rows])


# ------------------------------------------------------------------------ services


def test_parse_upload_accepts_plain_and_skab_csv():
    frame = services.parse_upload(csv_rows(5).encode(), max_rows=10)
    assert list(frame.columns) == list(SENSORS)
    assert len(frame) == 5
    assert frame.index.name == "timestamp"
    skab = (
        "datetime;Accelerometer1RMS;Accelerometer2RMS;Current;Pressure;Temperature;Thermocouple;"
        "Voltage;Volume Flow RateRMS;anomaly;changepoint\n"
        "2020-03-09 10:14:33;0.02;0.04;0.7;0.05;71.2;24.3;237.3;32.0;0.0;0.0\n"
        "2020-03-09 10:14:34;0.02;0.04;0.7;0.05;71.2;24.3;237.3;32.0;1.0;0.0\n"
    )
    parsed = services.parse_upload(skab.encode(), max_rows=10)
    assert LABEL in parsed.columns
    assert "changepoint" not in parsed.columns
    assert services.has_labels(parsed)
    assert not services.has_labels(frame)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (csv_rows(12), "more than 10 rows"),
        ("a,b\n1,2", "'timestamp'"),
        (csv_rows(3).replace("1.0", "x", 1), "'accel1_rms'"),
    ],
)
def test_parse_upload_rejects(raw, message):
    with pytest.raises(SchemaError, match=message):
        services.parse_upload(raw.encode(), max_rows=10)


def test_events_table():
    index = pd.date_range("2026-01-01", periods=6, freq="s")
    flags = np.array([0, 1, 1, 0, 0, 1], dtype=bool)
    table = services.events_table(index, np.array([0, 2.0, 3.0, 0, 0, 5.0]), flags)
    assert table["duration_s"].tolist() == [2, 1]
    assert table["max_score"].tolist() == [3.0, 5.0]
    assert services.events_table(index, np.zeros(6), np.zeros(6, dtype=bool)).empty


def test_models_and_leaderboard_sources(tmp_path: Path, models_dir: Path):
    settings = make_settings(tmp_path, models_dir=models_dir)
    models, failed = services.load_models(settings)
    assert len(models) == 4
    assert failed == []
    assert services.available_datasets(settings) == ["simulator"]
    assert services.get_leaderboard(settings)[2] == "no results yet"
    rows = [{"name": "x", "dataset": "simulator", "protocol": "global", "f1": 0.5}]
    settings.leaderboard_file.write_text(json.dumps(rows))
    board, runs, source = services.get_leaderboard(settings)
    assert board["name"].tolist() == ["x"]
    assert runs == []
    assert source.endswith("leaderboard.json")


@pytest.fixture
def mock_api(monkeypatch) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=[{"name": "m1"}])
        n = len(json.loads(request.content)["readings"])
        points = [{"score": None if i == 0 else 2.0, "is_anomaly": i == 2} for i in range(n)]
        return httpx.Response(200, json={"points": points, "threshold": 1.5})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: client.get(url, headers=kw["headers"]))
    monkeypatch.setattr(
        httpx, "post", lambda url, **kw: client.post(url, json=kw["json"], headers=kw["headers"])
    )
    return seen


def test_scoring_through_the_api_sends_the_key(tmp_path: Path, mock_api):
    settings = make_settings(tmp_path, api_url="http://api:8000/", dashboard_api_key=API_KEY)
    assert services.list_api_models(settings) == ["m1"]
    frame = services.parse_upload(csv_rows(3).encode(), max_rows=10)
    scores, flags, threshold = services.score_frame(settings, "m1", frame, None)
    assert np.isnan(scores[0])
    assert scores[1:].tolist() == [2.0, 2.0]
    assert flags.tolist() == [False, False, True]
    assert threshold == 1.5
    assert [r.url.path for r in mock_api] == ["/api/v1/models", "/api/v1/models/m1/score"]
    assert all(r.headers["X-API-Key"] == API_KEY for r in mock_api)


def test_local_scoring_matches_the_pipeline(tmp_path: Path, pipelines, dataset):
    pipeline = pipelines["zscore"]
    segment = dataset.experiment("cavitation/0")
    scores, flags, threshold = services.score_frame(
        make_settings(tmp_path), "local", segment.frame, pipeline
    )
    expected_scores, expected_flags = pipeline.predict(segment.values)
    np.testing.assert_array_equal(scores, expected_scores)
    assert np.array_equal(flags, expected_flags)
    assert threshold == pipeline.threshold


def test_charts_build(dataset):
    segment = dataset.experiment("cavitation/0")
    scores = np.linspace(0, 2, len(segment.frame))
    flags = scores > 1
    assert len(charts.sensors_figure(segment.frame, ["pressure", "current"]).data) >= 2
    fig = charts.detection_figure(segment.frame, "pressure", scores, flags, 1.0)
    assert fig.layout.shapes or fig.data
    board = pd.DataFrame([{"name": "a", "kind": "zscore", "f1": 0.5, "far": 0.1, "roc_auc": 0.8}])
    assert charts.metrics_bar(board, "f1", "F1").data
    assert charts.history_figure([{"epoch": 1, "train_loss": 1.0, "val_loss": 1.1}]).data
    assert charts.distribution_figure(segment.frame, "pressure").data


# ----------------------------------------------------------------------- app pages


@pytest.fixture
def app(tmp_path: Path, models_dir: Path, monkeypatch) -> AppTest:
    monkeypatch.setenv("IAD_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("IAD_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("IAD_RUNS_DIR", str(Path("runs").resolve()))
    monkeypatch.setenv("IAD_LEADERBOARD_FILE", str(Path("docs/results/leaderboard.json").resolve()))
    monkeypatch.delenv("IAD_API_URL", raising=False)
    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def goto(at: AppTest, page: str) -> AppTest:
    at.sidebar.radio(key="page").set_value(page)
    at.run()
    assert not at.exception, at.exception
    return at


def test_overview_page(app: AppTest):
    assert not app.exception
    assert app.title[0].value == "Industrial Anomaly Detector"
    assert any("4" in str(m.value) for m in app.metric)


def test_explore_page(app: AppTest):
    at = goto(app, "Explore data")
    assert at.selectbox(key="explore_dataset").value == "simulator"
    at.selectbox(key="explore_experiment").set_value("overheating/0")
    at.run()
    assert not at.exception


def test_experiments_page(app: AppTest):
    at = goto(app, "Experiments")
    assert not at.exception
    assert at.selectbox(key="exp_dataset").options


def test_detection_page_every_model(app: AppTest):
    at = goto(app, "Detection explorer")
    for model in at.selectbox(key="det_model").options:
        at.selectbox(key="det_model").set_value(model)
        at.run()
        assert not at.exception, model
        assert [m.label for m in at.metric] == ["F1", "Precision", "Recall", "Detection delay"]


def test_score_page_waits_for_upload(app: AppTest):
    at = goto(app, "Score your data")
    assert at.selectbox(key="score_model").options
    assert not at.error


def test_score_page_reports_unreachable_api(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("IAD_API_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    monkeypatch.setenv("IAD_MODELS_DIR", str(tmp_path))
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at = goto(at, "Score your data")
    assert "Cannot reach the scoring API" in at.error[0].value
