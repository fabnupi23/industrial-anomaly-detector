from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from iad.api.app import create_app
from iad.data.schema import SENSORS
from tests.conftest import API_KEY, make_settings

AUTH = {"X-API-Key": API_KEY}
MODEL = "sim-zscore"


def readings(dataset, name: str = "valve_closure/0", n: int | None = None) -> list[dict[str, Any]]:
    frame = dataset.experiment(name).frame.iloc[:n]
    return [
        {"timestamp": ts.isoformat(), **{s: float(row[s]) for s in SENSORS}}
        for ts, row in frame.iterrows()
    ]


@pytest.fixture
def client(tmp_path: Path, models_dir: Path) -> Iterator[TestClient]:
    settings = make_settings(tmp_path, models_dir=models_dir, api_keys=[API_KEY], max_rows=600)
    with TestClient(create_app(settings)) as c:
        yield c


def test_health_and_readiness(client: TestClient):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.headers["X-Content-Type-Options"] == "nosniff"
    assert health.headers["X-Request-ID"]
    ready = client.get("/ready").json()
    assert ready == {"status": "ok", "models": 4, "failed": []}


def test_api_key_is_required(client: TestClient, dataset):
    assert client.get("/api/v1/models").status_code == 401
    wrong = client.get("/api/v1/models", headers={"X-API-Key": "x" * 30})
    assert wrong.status_code == 401
    assert wrong.json()["code"] == "unauthorized"
    body = {"readings": readings(dataset, n=50)}
    assert client.post(f"/api/v1/models/{MODEL}/score", json=body).status_code == 401


def test_list_and_describe_models(client: TestClient):
    models = client.get("/api/v1/models", headers=AUTH).json()
    assert [m["name"] for m in models] == [
        "sim-conv-autoencoder",
        "sim-isolation-forest",
        "sim-lstm-autoencoder",
        "sim-zscore",
    ]
    assert all(m["sensors"] == list(SENSORS) and m["signed"] is False for m in models)
    detail = client.get(f"/api/v1/models/{MODEL}", headers=AUTH).json()
    assert detail["kind"] == "zscore"
    assert detail["description"] == "tiny zscore"
    assert detail["threshold_quantile"] == 0.99
    assert "train_points" in detail["training"]
    missing = client.get("/api/v1/models/nope", headers=AUTH)
    assert missing.status_code == 404
    assert missing.json()["code"] == "not_found"


def test_score_returns_points_events_and_summary(client: TestClient, dataset):
    rows = readings(dataset)
    response = client.post(f"/api/v1/models/{MODEL}/score", json={"readings": rows}, headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == MODEL
    assert body["window"] == 10
    assert len(body["points"]) == len(rows)
    assert body["points"][0]["score"] is None
    assert body["points"][9]["score"] is not None
    flagged = [p for p in body["points"] if p["is_anomaly"]]
    assert body["summary"] == {
        "points": len(rows),
        "scored": len(rows) - 9,
        "anomalies": len(flagged),
        "events": len(body["events"]),
    }
    assert body["summary"]["anomalies"] > 0
    assert sum(e["points"] for e in body["events"]) == len(flagged)
    assert all(e["max_score"] >= body["threshold"] for e in body["events"])


@pytest.mark.parametrize(
    ("mutate", "status", "fragment"),
    [
        (lambda r: r[:5], 422, "At least 10 readings"),
        (lambda r: r[:20] + r[:20], 422, "strictly increasing"),
        (lambda r: [{**r[0], "pressure": "NaN"}, *r[1:20]], 422, "finite"),
        (lambda r: [{**r[0], "extra": 1}, *r[1:20]], 422, "extra"),
        (lambda r: [{k: v for k, v in r[0].items() if k != "voltage"}, *r[1:20]], 422, "voltage"),
        (lambda r: [], 422, "readings"),
    ],
)
def test_score_validation(client: TestClient, dataset, mutate, status, fragment):
    body = {"readings": mutate(readings(dataset, n=60))}
    response = client.post(f"/api/v1/models/{MODEL}/score", json=body, headers=AUTH)
    assert response.status_code == status
    assert fragment in str(response.json()["detail"])
    assert response.json()["code"] == "invalid_input"


def test_row_and_body_limits(client: TestClient, dataset):
    rows = readings(dataset)  # 500 rows: allowed (max_rows=600)
    too_many = rows + rows[:150]  # the row limit is checked before anything else
    response = client.post(
        f"/api/v1/models/{MODEL}/score", json={"readings": too_many}, headers=AUTH
    )
    assert response.status_code == 413
    huge = b"{" + b" " * (600 * 512 + 1) + b"}"
    response = client.post(
        f"/api/v1/models/{MODEL}/score",
        content=huge,
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert response.status_code == 413
    assert response.json()["code"] == "too_large"


def test_every_model_kind_scores(client: TestClient, dataset):
    for name in ("sim-isolation-forest", "sim-conv-autoencoder", "sim-lstm-autoencoder"):
        response = client.post(
            f"/api/v1/models/{name}/score", json={"readings": readings(dataset, n=40)}, headers=AUTH
        )
        assert response.status_code == 200, name
        assert response.json()["summary"]["scored"] == 31


def test_tampered_bundles_are_reported_not_served(tmp_path: Path, models_dir: Path):
    copy = tmp_path / "models"
    shutil.copytree(models_dir, copy)
    (copy / "sim-isolation-forest" / "model.joblib").write_bytes(b"tampered")
    with TestClient(create_app(make_settings(tmp_path, models_dir=copy))) as c:
        ready = c.get("/ready").json()
        assert ready["models"] == 3
        assert ready["failed"] == ["sim-isolation-forest"]
        assert c.get("/api/v1/models/sim-isolation-forest").status_code == 404  # no keys: open


def test_not_ready_without_models(tmp_path: Path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        response = c.get("/ready")
        assert response.status_code == 503
        assert response.json()["status"] == "no_models"


def test_unexpected_errors_are_not_leaked(tmp_path: Path, models_dir: Path, monkeypatch, dataset):
    app = create_app(make_settings(tmp_path, models_dir=models_dir))
    with TestClient(app, raise_server_exceptions=False) as c:
        model = app.state.registry.models[MODEL]
        monkeypatch.setattr(model.pipeline, "predict", lambda values: 1 / 0)
        response = c.post(
            f"/api/v1/models/{MODEL}/score", json={"readings": readings(dataset, n=20)}
        )
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error", "code": "internal_error"}


def test_cors_is_opt_in(tmp_path: Path, models_dir: Path):
    settings = make_settings(tmp_path, models_dir=models_dir, cors_origins=["https://ops.example"])
    with TestClient(create_app(settings)) as c:
        response = c.get("/health", headers={"Origin": "https://ops.example"})
        assert response.headers["access-control-allow-origin"] == "https://ops.example"
