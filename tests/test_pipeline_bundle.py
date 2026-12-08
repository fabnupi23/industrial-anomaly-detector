from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from iad.bundle import (
    BundleError,
    list_bundles,
    load_bundle,
    read_manifest,
    save_bundle,
    validate_name,
)
from iad.data.preprocessing import Detrend
from iad.models import build_detector
from iad.pipeline import AnomalyPipeline
from tests.conftest import SIGNING_KEY, fit_tiny, strong_fault_auc


def test_pipeline_calibrates_threshold_on_normal_data(pipelines, dataset):
    pipeline = pipelines["zscore"]
    assert pipeline.quantile == 0.99
    assert np.isfinite(pipeline.threshold)
    assert pipeline.training["train_points"] + pipeline.training["calibration_points"] == 1500
    segment = dataset.experiment("valve_closure/0")
    _, flags = pipeline.predict(segment.values)
    assert flags.dtype == bool
    assert not flags[: pipeline.window - 1].any()
    assert flags[segment.labels == 1].mean() > flags[segment.labels == 0].mean()
    with pytest.raises(ValueError, match="expected shape"):
        pipeline.score(segment.values[:, :3])


def test_pipeline_fit_validation(dataset):
    normal = [s.values for s in dataset.normal]
    detector = build_detector("zscore", 10, 0, {})
    with pytest.raises(ValueError, match="calibration_fraction"):
        AnomalyPipeline.fit(detector, normal, calibration_fraction=0.9)
    with pytest.raises(ValueError, match="shorter than the window"):
        AnomalyPipeline.fit(build_detector("zscore", 400, 0, {}), normal)
    with pytest.raises(ValueError, match="unknown sensors to detrend: nope"):
        AnomalyPipeline.fit(detector, normal, detrend=Detrend(("nope",)))
    with pytest.raises(ValueError, match="twice the window"):
        AnomalyPipeline.fit(detector, normal, baseline_points=15)


def test_baseline_mode_normalises_each_stream(dataset):
    pipeline = fit_tiny(
        "zscore", dataset, baseline_points=100, detrend=Detrend(("temperature",), 60)
    )
    assert pipeline.baseline_points == 100
    assert pipeline.min_points == 100
    segment = dataset.experiment("valve_closure/0")
    shifted = segment.values + 50.0  # a constant offset (another day) is absorbed
    scores, flags = pipeline.predict(shifted)
    np.testing.assert_allclose(scores, pipeline.score(segment.values), equal_nan=True, atol=1e-6)
    assert not flags[:100].any()
    assert strong_fault_auc(scores[100:], segment.labels[100:]) > 0.8
    with pytest.raises(ValueError, match="at least 100 readings"):
        pipeline.score(segment.values[:50])


def test_bundle_roundtrip_preserves_scores(pipelines, dataset, tmp_path: Path):
    segment = dataset.experiment("cavitation/0")
    for kind, pipeline in pipelines.items():
        path = save_bundle(
            pipeline, tmp_path, kind.replace("_", "-"), metadata={"dataset": "simulator"}
        )
        restored, manifest = load_bundle(path)
        assert manifest["kind"] == kind
        assert manifest["metadata"] == {"dataset": "simulator"}
        assert "history" not in manifest["training"]["report"]
        assert restored.threshold == pipeline.threshold
        np.testing.assert_allclose(
            restored.score(segment.values),
            pipeline.score(segment.values),
            rtol=1e-6,
            equal_nan=True,
        )
    assert [p.name for p in list_bundles(tmp_path)] == [
        "conv-autoencoder",
        "isolation-forest",
        "lstm-autoencoder",
        "zscore",
    ]
    assert list_bundles(tmp_path / "missing") == []


def test_bundle_with_baseline_and_detrend_roundtrip(dataset, tmp_path: Path):
    pipeline = fit_tiny(
        "zscore", dataset, baseline_points=100, detrend=Detrend(("thermocouple",), 30)
    )
    restored, manifest = load_bundle(save_bundle(pipeline, tmp_path, "baseline"))
    assert manifest["baseline_points"] == 100
    assert manifest["detrend"] == {"sensors": ["thermocouple"], "window": 30}
    assert restored.detrend == pipeline.detrend
    assert restored.baseline_points == 100


def test_save_replaces_existing_bundle_atomically(pipelines, tmp_path: Path):
    save_bundle(pipelines["isolation_forest"], tmp_path, "model")
    save_bundle(pipelines["zscore"], tmp_path, "model")
    assert read_manifest(tmp_path / "model")["kind"] == "zscore"
    assert not (tmp_path / "model" / "model.joblib").exists()
    assert [p.name for p in tmp_path.iterdir()] == ["model"]  # no staging leftovers


def test_failed_save_leaves_no_staging_dir(pipelines, tmp_path: Path, monkeypatch):
    def boom(directory):
        raise OSError("disk full")

    monkeypatch.setattr(pipelines["zscore"].detector, "save", boom)
    with pytest.raises(OSError, match="disk full"):
        save_bundle(pipelines["zscore"], tmp_path, "model")
    assert list(tmp_path.iterdir()) == []


def test_tampered_model_file_is_refused(pipelines, tmp_path: Path):
    path = save_bundle(pipelines["isolation_forest"], tmp_path, "iforest")
    (path / "model.joblib").write_bytes(b"not the model")
    with pytest.raises(BundleError, match=r"checksum mismatch for iforest/model\.joblib"):
        load_bundle(path)


def test_missing_or_escaping_files_are_refused(pipelines, tmp_path: Path):
    path = save_bundle(pipelines["conv_autoencoder"], tmp_path, "conv")
    (path / "model.pt").unlink()
    with pytest.raises(BundleError, match=r"missing model\.pt"):
        load_bundle(path)
    manifest = read_manifest(path)
    manifest["files"] = {"../outside.pt": "0" * 64}
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match=r"missing \.\./outside\.pt"):
        load_bundle(path)


def test_signed_bundles(pipelines, tmp_path: Path):
    signed = save_bundle(pipelines["zscore"], tmp_path, "signed", signing_key=SIGNING_KEY)
    unsigned = save_bundle(pipelines["zscore"], tmp_path, "unsigned")
    _, manifest = load_bundle(signed, signing_key=SIGNING_KEY)
    assert len(manifest["signature"]) == 64
    with pytest.raises(BundleError, match="unsigned or its signature is invalid"):
        load_bundle(signed, signing_key=SIGNING_KEY + "x")
    with pytest.raises(BundleError, match="unsigned"):
        load_bundle(unsigned, signing_key=SIGNING_KEY)
    manifest["threshold"]["value"] = 1e9  # tampering with any field breaks the signature
    (signed / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="signature is invalid"):
        load_bundle(signed, signing_key=SIGNING_KEY)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "no manifest"),
        ("{not json", "invalid manifest"),
        (json.dumps({"format_version": 99}), "unsupported bundle format"),
        (json.dumps({"format_version": 1, "kind": "evil", "files": {}}), "unknown detector kind"),
    ],
)
def test_malformed_manifests(tmp_path: Path, content, message):
    (tmp_path / "b").mkdir()
    if content is not None:
        (tmp_path / "b" / "manifest.json").write_text(content)
    with pytest.raises(BundleError, match=message):
        load_bundle(tmp_path / "b")


@pytest.mark.parametrize("name", ["ok-name_1", "a"])
def test_valid_names(name):
    assert validate_name(name) == name


@pytest.mark.parametrize("name", ["", "Upper", "../x", "a/b", "-lead", "x" * 65])
def test_invalid_names(name):
    with pytest.raises(BundleError, match="bundle names"):
        validate_name(name)
