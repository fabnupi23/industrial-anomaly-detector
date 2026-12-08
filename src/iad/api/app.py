"""FastAPI scoring service.

Models are loaded from ``IAD_MODELS_DIR`` once at startup (each bundle verified, see
:mod:`iad.bundle`) and served read-only. Scoring is CPU-bound, so the endpoint is a plain
``def``: FastAPI runs it in its worker thread pool instead of blocking the event loop.

No ``from __future__ import annotations`` here: FastAPI must resolve the annotations of the
dependencies defined inside :func:`create_app` at runtime, and postponed (string)
annotations cannot see those local names.
"""

import hmac
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Annotated, Any

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from iad import __version__
from iad.api.schemas import (
    Event,
    Health,
    ModelDetail,
    ModelInfo,
    PointScore,
    Readiness,
    ScoreRequest,
    ScoreResponse,
    ScoreSummary,
)
from iad.bundle import BundleError, list_bundles, load_bundle
from iad.config import Settings, get_settings
from iad.evaluation import runs
from iad.logs import configure_logging
from iad.pipeline import AnomalyPipeline

logger = logging.getLogger("iad.api")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


@dataclass
class LoadedModel:
    pipeline: AnomalyPipeline
    manifest: dict[str, Any]


@dataclass
class Registry:
    models: dict[str, LoadedModel] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, settings: Settings) -> "Registry":
        registry = cls()
        key = settings.model_signing_key.get_secret_value() if settings.model_signing_key else None
        for directory in list_bundles(settings.models_dir):
            try:
                pipeline, manifest = load_bundle(directory, signing_key=key)
            except (BundleError, ValueError, KeyError, OSError) as exc:
                registry.failed.append(directory.name)
                logger.error("model_rejected", extra={"model": directory.name, "reason": str(exc)})
                continue
            registry.models[manifest["name"]] = LoadedModel(pipeline, manifest)
            logger.info("model_loaded", extra={"model": manifest["name"], "kind": manifest["kind"]})
        return registry


def _info(manifest: dict[str, Any]) -> dict[str, Any]:
    metadata = manifest.get("metadata", {})
    return {
        "name": manifest["name"],
        "kind": manifest["kind"],
        "window": manifest["window"],
        "baseline_points": manifest.get("baseline_points"),
        "threshold": manifest["threshold"]["value"],
        "threshold_quantile": manifest["threshold"]["quantile"],
        "sensors": manifest["sensors"],
        "dataset": metadata.get("dataset"),
        "created_at": manifest["created_at"],
        "signed": "signature" in manifest,
        "evaluation": metadata.get("evaluation"),
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.registry = Registry.load(settings)
        if not settings.api_keys:
            logger.warning("api_auth_disabled", extra={"environment": settings.environment})
        yield

    app = FastAPI(
        title="Industrial Anomaly Detector API",
        version=__version__,
        description="Scores industrial sensor readings with trained anomaly detection models.",
        lifespan=lifespan,
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["X-API-Key", "Content-Type"],
        )

    max_body_bytes = settings.max_rows * 512

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        if len(request_id) > 64 or not request_id.isprintable():
            request_id = uuid.uuid4().hex
        # Refuse oversized bodies before they are read and parsed (~400 bytes per reading).
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > max_body_bytes:
            response: Response = JSONResponse(
                status_code=413,
                content={"detail": f"Body larger than {max_body_bytes} bytes", "code": "too_large"},
            )
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        codes = {401: "unauthorized", 404: "not_found", 413: "too_large", 422: "invalid_input"}
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "code": codes.get(exc.status_code, "error")},
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in exc.errors()[:20]
        ]
        return JSONResponse(status_code=422, content={"detail": errors, "code": "invalid_input"})

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_error")
        return JSONResponse(
            status_code=500, content={"detail": "Internal server error", "code": "internal_error"}
        )

    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_api_key(key: Annotated[str | None, Depends(api_key_header)]) -> None:
        if not settings.api_keys:
            return
        if key is None or not any(
            hmac.compare_digest(key.encode(), k.get_secret_value().encode())
            for k in settings.api_keys
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid API key",
                headers={"WWW-Authenticate": "API-Key"},
            )

    def registry(request: Request) -> Registry:
        return request.app.state.registry  # type: ignore[no-any-return]

    def get_model(name: str, reg: Annotated[Registry, Depends(registry)]) -> LoadedModel:
        model = reg.models.get(name)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        return model

    authorized = Depends(require_api_key)

    @app.get("/health", response_model=Health, tags=["health"])
    def health() -> Health:
        return Health(status="ok", version=__version__)

    @app.get(
        "/ready",
        response_model=Readiness,
        tags=["health"],
        responses={503: {"model": Readiness, "description": "No model loaded"}},
    )
    def ready(response: Response, reg: Annotated[Registry, Depends(registry)]) -> Readiness:
        if not reg.models:
            response.status_code = 503
        return Readiness(
            status="ok" if reg.models else "no_models", models=len(reg.models), failed=reg.failed
        )

    @app.get(
        "/api/v1/models",
        response_model=list[ModelInfo],
        dependencies=[authorized],
        tags=["models"],
    )
    def list_models(reg: Annotated[Registry, Depends(registry)]) -> list[dict[str, Any]]:
        return [_info(m.manifest) for _, m in sorted(reg.models.items())]

    @app.get(
        "/api/v1/models/{name}",
        response_model=ModelDetail,
        dependencies=[authorized],
        tags=["models"],
        responses={404: {"description": "Unknown model"}},
    )
    def model_detail(model: Annotated[LoadedModel, Depends(get_model)]) -> dict[str, Any]:
        manifest = model.manifest
        return _info(manifest) | {
            "params": manifest["params"],
            "training": manifest.get("training", {}),
            "description": manifest.get("metadata", {}).get("description", ""),
        }

    @app.post(
        "/api/v1/models/{name}/score",
        response_model=ScoreResponse,
        dependencies=[authorized],
        tags=["scoring"],
        responses={404: {"description": "Unknown model"}, 413: {"description": "Too many rows"}},
    )
    def score(
        body: ScoreRequest, model: Annotated[LoadedModel, Depends(get_model)]
    ) -> ScoreResponse:
        readings = body.readings
        pipeline = model.pipeline
        if len(readings) > settings.max_rows:
            raise HTTPException(status_code=413, detail=f"At most {settings.max_rows} readings")
        if len(readings) < pipeline.min_points:
            raise HTTPException(
                status_code=422,
                detail=f"At least {pipeline.min_points} readings are needed "
                "(the model window, or its baseline period)",
            )
        stamps = [r.timestamp for r in readings]
        if any(b <= a for a, b in pairwise(stamps)):
            raise HTTPException(status_code=422, detail="Timestamps must be strictly increasing")
        values = np.array(
            [[getattr(r, s) for s in pipeline.sensors] for r in readings], dtype=np.float64
        )
        scores, flags = pipeline.predict(values)
        events = []
        for start, end in runs(flags):
            events.append(
                Event(
                    start=stamps[start],
                    end=stamps[end],
                    points=end - start + 1,
                    max_score=float(np.max(scores[start : end + 1])),
                )
            )
        return ScoreResponse(
            model=model.manifest["name"],
            kind=model.manifest["kind"],
            window=pipeline.window,
            threshold=pipeline.threshold,
            summary=ScoreSummary(
                points=len(readings),
                scored=int(np.isfinite(scores).sum()),
                anomalies=int(flags.sum()),
                events=len(events),
            ),
            events=events,
            points=[
                PointScore(
                    timestamp=t,
                    score=float(s) if np.isfinite(s) else None,
                    is_anomaly=bool(f),
                )
                for t, s, f in zip(stamps, scores, flags, strict=True)
            ],
        )

    return app
