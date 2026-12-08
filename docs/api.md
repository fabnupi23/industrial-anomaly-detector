# Scoring API reference

The API serves the model bundles found in `IAD_MODELS_DIR`. Each bundle is verified when the
API starts (checksums, plus a signature when `IAD_MODEL_SIGNING_KEY` is set) and is then
read-only. When the service runs, the interactive OpenAPI documentation is at `/docs`.

## Authentication

Send one of the configured keys in the `X-API-Key` header.

- Keys come from `IAD_API_KEYS` (comma-separated, at least 24 characters each). They are
  compared in constant time.
- With `IAD_ENVIRONMENT=production` the service refuses to start without keys.
- In development, an empty `IAD_API_KEYS` disables authentication and logs a warning.

`/health` and `/ready` never require a key, so orchestrators can probe them.

## Endpoints

### `GET /health`

Liveness: `{"status": "ok", "version": "1.0.0"}`.

### `GET /ready`

Readiness. Returns 200 when at least one model is loaded, 503 otherwise. The `failed` field
lists bundles that were rejected (tampered, unsigned when a signature is required, or
unreadable). The reasons are logged, not returned.

```json
{ "status": "ok", "models": 2, "failed": [] }
```

### `GET /api/v1/models`

The loaded models, sorted by name:

```json
[
  {
    "name": "simulator-conv-ae",
    "kind": "conv_autoencoder",
    "window": 30,
    "baseline_points": null,
    "threshold": 0.5096,
    "threshold_quantile": 0.99,
    "sensors": ["accel1_rms", "accel2_rms", "current", "pressure",
                "temperature", "thermocouple", "voltage", "flow_rate"],
    "dataset": "simulator",
    "created_at": "2026-12-08T22:42:28+00:00",
    "signed": true,
    "evaluation": { "f1": 0.761, "far": 0.073, "mar": 0.242, "roc_auc": 0.852 }
  }
]
```

`evaluation` holds the metrics of the experiment that produced the bundle.
`baseline_points` is set for per-stream baseline models (see below).

### `GET /api/v1/models/{name}`

The same fields, plus `params` (hyperparameters), `training` (the number of training and
calibration points, fit time, epochs and best validation loss) and `description`.

### `POST /api/v1/models/{name}/score`

Request: consecutive readings of one stream, oldest first.

```json
{
  "readings": [
    {
      "timestamp": "2026-01-05T08:00:00Z",
      "accel1_rms": 0.21, "accel2_rms": 0.27, "current": 2.2, "pressure": 0.38,
      "temperature": 89.6, "thermocouple": 26.9, "voltage": 237.4, "flow_rate": 121.8
    }
  ]
}
```

Rules:

- All eight sensors are required. Values must be finite numbers, and unknown fields are
  rejected.
- Timestamps must be strictly increasing.
- The request needs at least `window` readings. Baseline models need at least
  `baseline_points` readings: their first `baseline_points` readings are the stream's
  reference and never raise alarms.
- At most `IAD_MAX_ROWS` readings (default 20,000) are accepted. The body size is capped at
  `IAD_MAX_ROWS × 512` bytes and checked before the body is parsed.

Response (a local run of the simulated valve closure used in the CI smoke test):

```jsonc
{
  "model": "simulator-conv-ae",
  "kind": "conv_autoencoder",
  "window": 30,
  "threshold": 0.5096,
  "summary": { "points": 1200, "scored": 1171, "anomalies": 457, "events": 17 },
  "events": [
    { "start": "2026-01-06T08:00:29", "end": "2026-01-06T08:00:36", "points": 8, "max_score": 0.655 }
  ],
  "points": [
    { "timestamp": "2026-01-06T08:00:00", "score": null, "is_anomaly": false }
  ]
}
```

- `score` is `null` until a full window is available.
- `is_anomaly` is `score >= threshold`, except inside a baseline period.
- An event is a run of consecutive flagged readings. Events are not merged or debounced.

## Errors

Every error has the same shape, `{"detail": …, "code": …}`.

| Status | `code` | When |
|---|---|---|
| 401 | `unauthorized` | Missing or wrong `X-API-Key` |
| 404 | `not_found` | Unknown model name |
| 413 | `too_large` | More than `IAD_MAX_ROWS` readings, or body above the byte cap |
| 422 | `invalid_input` | Schema violation (`detail` lists up to 20 field errors), too few readings, or non-increasing timestamps |
| 500 | `internal_error` | Unexpected failure; details are logged, not returned |

## Response headers

Every response carries:

- `X-Request-ID`, echoed from the request when it is printable and at most 64 characters,
  otherwise generated.
- `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`
  and `Cache-Control: no-store`.

CORS is off unless `IAD_CORS_ORIGINS` is set.
