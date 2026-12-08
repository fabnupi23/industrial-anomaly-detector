from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from iad import cli
from iad.config import Settings, get_settings
from iad.logs import JsonFormatter, configure_logging
from tests.conftest import API_KEY, SIGNING_KEY

SIM = {"seed": 3, "normal_points": 1500, "experiment_points": 500, "experiments_per_fault": 1}


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("IAD_MODEL_SIGNING_KEY", "IAD_API_KEYS", "IAD_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def write_config(path: Path, **overrides) -> Path:
    data = {
        "name": path.stem,
        "dataset": "simulator",
        "model": {"kind": "zscore", "window": 10},
        "simulator": SIM,
    } | overrides
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))
    return path


def test_experiment_report_train_and_models(tmp_path: Path, capsys, monkeypatch):
    configs = tmp_path / "configs"
    write_config(configs / "sim-a.yaml")
    write_config(
        configs / "sim-b.yaml",
        model={"kind": "isolation_forest", "window": 10, "params": {"n_estimators": 10}},
    )
    assert cli.main(["experiment", "run", str(configs)]) == 0
    out = capsys.readouterr().out
    assert "==> sim-a (simulator, global, zscore)" in out
    assert "ROC-AUC" in out
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["sim-a", "sim-b"]
    assert not (tmp_path / "models").exists()  # experiments do not export unless asked

    assert cli.main(["report", "--out", "r.md", "--json", "r.json"]) == 0
    assert "from 2 run(s)" in capsys.readouterr().out
    assert len(json.loads((tmp_path / "r.json").read_text())) == 2

    monkeypatch.setenv("IAD_MODEL_SIGNING_KEY", SIGNING_KEY)
    get_settings.cache_clear()
    assert cli.main(["train", str(configs / "sim-a.yaml")]) == 0
    assert "bundle:" in capsys.readouterr().out
    assert cli.main(["models"]) == 0
    assert "OK   sim-a: zscore, window 10" in capsys.readouterr().out
    assert "signed"

    (tmp_path / "models" / "sim-a" / "manifest.json").write_text("{}")
    assert cli.main(["models"]) == 1
    assert "FAIL sim-a" in capsys.readouterr().out


def test_models_and_configs_missing(tmp_path: Path, capsys):
    assert cli.main(["models"]) == 1
    assert "no bundles" in capsys.readouterr().out
    (tmp_path / "empty").mkdir()
    assert cli.main(["experiment", "run", str(tmp_path / "empty")]) == 2


def test_data_info_and_simulator_eda(tmp_path: Path, capsys):
    assert cli.main(["--data-dir", str(tmp_path / "d"), "data", "info"]) == 0
    out = capsys.readouterr().out
    assert "35 files, not downloaded" in out
    assert "simulator: always available" in out
    assert cli.main(["eda", "--dataset", "simulator", "--out", "eda"]) == 0
    assert {p.name for p in (tmp_path / "eda").iterdir()} >= {"README.md", "drift.png"}


def test_data_download_uses_the_verified_downloader(tmp_path: Path, capsys, monkeypatch):
    calls: list[Path] = []
    monkeypatch.setattr("iad.data.skab.download_skab", lambda d: calls.append(d) or 35)
    assert cli.main(["--data-dir", "d", "data", "download"]) == 0
    assert calls == [Path("d")]
    assert "35 file(s) downloaded" in capsys.readouterr().out


# -------------------------------------------------------------------------- config


def test_api_keys_from_env_are_split_and_checked(monkeypatch):
    monkeypatch.setenv("IAD_API_KEYS", f" {API_KEY} , {API_KEY}x ")
    keys = Settings(_env_file=None).api_keys  # type: ignore[call-arg]
    assert [k.get_secret_value() for k in keys] == [API_KEY, API_KEY + "x"]
    assert API_KEY not in repr(Settings(_env_file=None))  # type: ignore[call-arg]
    monkeypatch.setenv("IAD_API_KEYS", "short")
    with pytest.raises(ValidationError, match="at least 24 characters"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_production_requires_keys_and_strong_signing_key(monkeypatch):
    monkeypatch.setenv("IAD_ENVIRONMENT", "production")
    with pytest.raises(ValidationError, match="IAD_API_KEYS is required in production"):
        Settings(_env_file=None)  # type: ignore[call-arg]
    monkeypatch.setenv("IAD_API_KEYS", API_KEY)
    assert Settings(_env_file=None).environment == "production"  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="at least 32 characters"):
        Settings(_env_file=None, model_signing_key="weak")  # type: ignore[call-arg]


def test_json_logging(capsys):
    configure_logging("INFO", json_lines=True)
    logging.getLogger("iad.test").info("hello", extra={"model": "m1"})
    record = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert record["message"] == "hello"
    assert record["model"] == "m1"
    assert record["level"] == "INFO"
    try:
        raise ValueError("boom")
    except ValueError:
        rec = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", None, sys.exc_info())
    assert "boom" in json.loads(JsonFormatter().format(rec))["exception"]
    configure_logging("WARNING", json_lines=False)
