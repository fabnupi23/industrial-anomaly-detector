"""Model bundles: a directory with a manifest, the detector state and checksums.

```
models/<name>/
├── manifest.json   name, kind, window, params, scaler, threshold, training info,
│                   SHA-256 of every file, optional HMAC signature
└── model.pt | model.joblib
```

Loading verifies every file's checksum before anything is deserialised. PyTorch weights are
loaded with ``weights_only=True``. scikit-learn models are pickles (joblib), so the bundle is a
trust boundary: with ``IAD_MODEL_SIGNING_KEY`` set, bundles are signed when saved and any
unsigned or tampered bundle is refused when loaded.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from iad import __version__
from iad.data.preprocessing import Detrend, StandardScaler
from iad.models import DETECTORS, build_detector
from iad.pipeline import AnomalyPipeline

FORMAT_VERSION = 1
MANIFEST = "manifest.json"
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class BundleError(RuntimeError):
    """A bundle is missing, malformed, tampered with or unsigned."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(manifest: dict[str, Any]) -> bytes:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def _sign(manifest: dict[str, Any], key: str) -> str:
    return hmac.new(key.encode(), _canonical(manifest), hashlib.sha256).hexdigest()


def validate_name(name: str) -> str:
    if not NAME_PATTERN.fullmatch(name):
        raise BundleError(
            "bundle names use lowercase letters, digits, '-' and '_' (max 64 characters)"
        )
    return name


def save_bundle(
    pipeline: AnomalyPipeline,
    models_dir: Path,
    name: str,
    *,
    metadata: dict[str, Any] | None = None,
    signing_key: str | None = None,
) -> Path:
    """Writes the bundle atomically (a temp dir renamed into place)."""
    validate_name(name)
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / name
    staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=models_dir))
    try:
        files = pipeline.detector.save(staging)
        manifest: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "name": name,
            "kind": pipeline.detector.kind,
            "window": pipeline.window,
            "seed": pipeline.detector.seed,
            "params": pipeline.detector.params(),
            "sensors": list(pipeline.sensors),
            "scaler": pipeline.scaler.to_dict(),
            "detrend": pipeline.detrend.to_dict(),
            "baseline_points": pipeline.baseline_points,
            "threshold": {"value": pipeline.threshold, "quantile": pipeline.quantile},
            "training": {k: v for k, v in pipeline.training.items() if k != "report"}
            | {"report": _summary(pipeline.training.get("report", {}))},
            "metadata": metadata or {},
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "iad_version": __version__,
            "files": {f: _sha256(staging / f) for f in files},
        }
        if signing_key:
            manifest["signature"] = _sign(manifest, signing_key)
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        staging.replace(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    """Training report without the per-epoch history (kept in the experiment run)."""
    return {k: v for k, v in report.items() if k != "history"}


def read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / MANIFEST
    if not path.is_file():
        raise BundleError(f"no manifest in {directory}")
    try:
        manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleError(f"invalid manifest in {directory}: {exc}") from exc
    if manifest.get("format_version") != FORMAT_VERSION:
        raise BundleError(f"unsupported bundle format in {directory}")
    return manifest


def load_bundle(
    directory: Path, *, signing_key: str | None = None
) -> tuple[AnomalyPipeline, dict[str, Any]]:
    manifest = read_manifest(directory)
    if signing_key:
        signature = manifest.get("signature")
        if not isinstance(signature, str) or not hmac.compare_digest(
            signature, _sign(manifest, signing_key)
        ):
            raise BundleError(f"bundle {directory.name} is unsigned or its signature is invalid")
    files = manifest.get("files", {})
    for filename, digest in files.items():
        path = directory / filename
        if "/" in filename or "\\" in filename or not path.is_file():
            raise BundleError(f"bundle {directory.name} is missing {filename}")
        if not hmac.compare_digest(_sha256(path), digest):
            raise BundleError(f"checksum mismatch for {directory.name}/{filename}")
    kind = manifest.get("kind")
    if kind not in DETECTORS:
        raise BundleError(f"unknown detector kind {kind!r}")
    detector = DETECTORS[kind].load(directory, int(manifest["window"]), dict(manifest["params"]))
    detector.seed = int(manifest.get("seed", 42))
    pipeline = AnomalyPipeline(
        detector=detector,
        scaler=StandardScaler.from_dict(manifest["scaler"]),
        threshold=float(manifest["threshold"]["value"]),
        quantile=float(manifest["threshold"]["quantile"]),
        sensors=tuple(manifest["sensors"]),
        training=dict(manifest.get("training", {})),
        detrend=Detrend.from_dict(manifest.get("detrend")),
        baseline_points=manifest.get("baseline_points"),
    )
    return pipeline, manifest


def list_bundles(models_dir: Path) -> list[Path]:
    if not models_dir.is_dir():
        return []
    return sorted(p for p in models_dir.iterdir() if p.is_dir() and (p / MANIFEST).is_file())


__all__ = [
    "BundleError",
    "build_detector",
    "list_bundles",
    "load_bundle",
    "read_manifest",
    "save_bundle",
]
