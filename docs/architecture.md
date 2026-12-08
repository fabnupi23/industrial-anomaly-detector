# Architecture

## Design goals

1. **The same code path in research and production.** The pipeline object the experiments
   evaluate is the object that gets saved, served and shown in the dashboard. Nothing is
   reimplemented for serving.
2. **No silent leakage.** Windows are causal. Thresholds come from normal data. Points used
   for training or as a baseline are never evaluated.
3. **Artefacts that cannot be swapped unnoticed.** Data and models are verified by hash, and
   models also by signature when a key is configured.
4. **Runs on a laptop.** CPU-only PyTorch, a 4.4 MB dataset, and the whole experiment matrix
   in about 3 minutes.

## Components

```mermaid
flowchart TB
    subgraph data["iad.data"]
        schema[schema<br/>SENSORS, Segment, Dataset,<br/>validate_frame]
        skab[skab<br/>download + verify + load]
        sim[simulator<br/>pump loop + 6 faults]
        pre[preprocessing<br/>Detrend, StandardScaler,<br/>causal windows]
    end
    subgraph models["iad.models"]
        base[Detector ABC<br/>fit · score_windows · save · load]
        z[ZScoreDetector]
        iso[IsolationForestDetector]
        ae[AutoencoderDetector<br/>Conv1D · LSTM]
    end
    pipe[iad.pipeline.AnomalyPipeline]
    thr[iad.thresholds]
    ev[iad.evaluation]
    exp[iad.experiments<br/>configs · protocols · reports]
    bundle[iad.bundle<br/>manifest · SHA-256 · HMAC]
    api[iad.api<br/>FastAPI]
    dash[iad.dashboard<br/>Streamlit]
    cli[iad.cli]

    skab --> schema
    sim --> schema
    pipe --> pre
    pipe --> base
    base --> z & iso & ae
    pipe --> thr
    exp --> pipe & ev & bundle & skab & sim
    api --> bundle & ev
    dash --> bundle & exp & ev
    cli --> exp & bundle & api & dash
```

### `Detector` interface

```python
class Detector(ABC):
    window: int

    def fit(self, train: list[np.ndarray], val: list[np.ndarray]) -> dict: ...
    def score_windows(self, batch: np.ndarray) -> np.ndarray: ...  # (n, window, sensors) -> (n,)
    def params(self) -> dict: ...
    def save(self, directory: Path) -> list[str]: ...  # files written
    @classmethod
    def load(cls, directory: Path, window: int, params: dict) -> Detector: ...
```

- `Detector.score(values)` turns a stream into per-point scores: one score per causal
  window, and `NaN` for the first `window − 1` points.
- A new model is one subclass plus an entry in `iad.models.DETECTORS`. The pipeline,
  experiments, bundles, API and dashboard then work with it unchanged.

### `AnomalyPipeline`

The pipeline is `Detrend → scaler → Detector → threshold`. It runs in one of two modes:

- **Fixed scaling**: one mean and std, fitted on the training data.
- **Per-stream baseline** (`baseline_points = N`): every stream is standardised with the
  statistics of its own first *N* readings. At scoring time the same thing happens, so
  `min_points = N` and no alarm is raised inside those first *N* readings
  (`AnomalyPipeline.flag`).

`predict` and the dashboard both use `flag`, so the API, the dashboard and the experiments
apply one alarm rule.

### Model bundles

```
models/skab-conv-ae/
├── manifest.json    # kind, window, params, sensors, scaler, detrend, baseline_points,
│                    # threshold, training report, metadata, files{name: sha256}, signature
└── model.pt         # or model.joblib (Isolation Forest); the z-score model has no file
```

**Saving** writes to a temporary sibling directory and then swaps it in. A failed save
leaves nothing behind and never a half-written bundle.

**Loading** checks, in order:

1. The format version.
2. The signature, when a key is configured. It is an HMAC-SHA256 over the canonical JSON of
   the manifest without its `signature` field, so changing any field (even the threshold)
   breaks it.
3. That every listed file resolves inside the bundle directory.
4. The SHA-256 of each file.

Only then are the weights deserialised: `torch.load(weights_only=True)` for PyTorch, and
joblib for scikit-learn, which is why the checksum check must come first.

## Deployment

```mermaid
flowchart LR
    env[.env<br/>API keys, signing key] -.-> trainer & api & dashboard
    trainer["trainer (one-shot)<br/>iad data download (skab)<br/>iad train configs/deploy/…<br/>iad models"] -->|signed bundles| vol[(models volume)]
    vol -->|read-only| api["api<br/>iad serve :8000<br/>read-only rootfs"]
    vol -->|read-only| dashboard["dashboard<br/>iad dashboard :8501"]
    dashboard -->|X-API-Key| api
    user((user)) -->|127.0.0.1:8501| dashboard
    client((client)) -->|127.0.0.1:8000| api
```

- **One image for all three roles.** It is a multi-stage build that installs CPU-only
  PyTorch first, runs as uid 10001 and carries the experiment configs and the committed
  leaderboard.
- **Startup order.** `api` starts only when `trainer` exits successfully, and `dashboard`
  only when `api` is healthy.
- **Shared signing key.** The trainer signs every bundle; the API and dashboard refuse
  anything unsigned or modified.

## Configuration

All settings are environment variables with the `IAD_` prefix (see `.env.example`), read by
`iad.config.Settings` (pydantic-settings).

Secrets are typed as `SecretStr`, so they never appear in reprs or logs. Validation runs at
start-up:

- each API key has at least 24 characters;
- the signing key has at least 32 characters;
- production refuses to start without keys.

## Logging

The services log JSON lines (`IAD_LOG_JSON=true`), each with the logger name, level and
structured fields such as `model`, `kind` and `experiment`. Requests carry an `X-Request-ID`.
Rejected bundles are logged with their reason. Keys and request bodies are never logged.
