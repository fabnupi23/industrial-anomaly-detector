# Industrial Anomaly Detector

[![CI](https://github.com/fabnupi23/industrial-anomaly-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/fabnupi23/industrial-anomaly-detector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15%20CPU-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

Anomaly detection for industrial IoT sensor streams. Four detectors (a z-score baseline,
Isolation Forest and two PyTorch autoencoders) are compared under three evaluation protocols
on [SKAB](https://github.com/waico/SKAB), a public benchmark recorded on a real
water-circulation testbed. The best deployable models are served through an authenticated
FastAPI scoring service and explored in a Streamlit dashboard.

The project is built around one question: **what does it take for an anomaly detector to
work on real plant data, and how do you measure that honestly?** The short answer, backed by
the experiments below, is that day-to-day drift matters more than the choice of model, and
that F1 alone rewards detectors an operator would switch off.

![Detection explorer](docs/images/detection.png)

## Contents

- [Highlights](#highlights)
- [Results](#results)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Scoring API](#scoring-api)
- [Dashboard](#dashboard)
- [Experiments and reproducibility](#experiments-and-reproducibility)
- [Security](#security)
- [Testing and quality](#testing-and-quality)
- [Limitations](#limitations)
- [Project structure](#project-structure)

## Highlights

- **Four detectors behind one interface.** Each one turns a causal sliding window into a score:
  z-score, Isolation Forest on 48 window features, and 1-D convolutional and LSTM
  autoencoders whose reconstruction error is the score. Training is seeded and deterministic:
  re-running a config reproduces its metrics exactly.
- **Thresholds come from normal data only.** Each threshold is a quantile of the scores on
  held-out normal operation. The best threshold that hindsight on the test labels could pick
  (the *oracle F1*) is reported as a ceiling and never used for decisions.
- **Three protocols that answer different questions.** *Global* asks whether one model
  trained on a fault-free day carries over to other days. *Per-experiment* is the SKAB
  protocol, with a model fitted on the start of each recording. *Pooled* uses one deployable
  model and standardises each stream against its own first minutes.
- **Operator metrics next to the ML ones.** Reports include false alarm rate (FAR), missed
  alarm rate (MAR), event recall, detection delay and false alarms per hour, alongside F1,
  ROC-AUC and PR-AUC.
- **Model bundles you can trust.** Each bundle has a manifest with SHA-256 checksums per file
  and an optional HMAC signature. PyTorch weights load with `weights_only=True`; joblib files
  load only after their checksum is verified. Unsigned or tampered bundles are refused.
- **Production-shaped service.** The scoring API requires an API key and caps the request
  body before parsing it. It validates every reading, adds security headers and returns
  structured errors. It runs in a non-root container with a read-only filesystem.
- **Data provenance.** SKAB (GPL-3.0) is never redistributed. It is downloaded from a pinned
  commit and every file is SHA-256-verified. A deterministic simulator of the same plant
  covers tests, CI and the offline demo.

## Results

These are real runs of the 20 configurations in [`configs/experiments/`](configs/experiments)
on SKAB (34 labelled fault experiments, 37,401 points at 1 Hz, 34.9 % labelled anomalous).
The full tables, per fault group, are in [docs/experiments.md](docs/experiments.md), which
`iad report` generates.

| Protocol | Model | F1 | FAR | MAR | ROC-AUC | Event recall |
|---|---|---:|---:|---:|---:|---:|
| Global (trained on the fault-free day) | Conv1D autoencoder | 0.554 | **0.858** | 0.029 | 0.577 | 1.000 |
| Global | Z-score baseline | 0.538 | 0.891 | 0.030 | 0.605 | 1.000 |
| Per-experiment (SKAB protocol), raw | Z-score baseline | 0.763 | 0.611 | 0.058 | 0.778 | 1.000 |
| Per-experiment, thermal detrend | Z-score baseline | 0.767 | **0.321** | 0.206 | 0.813 | 0.971 |
| Per-experiment, thermal detrend | Conv1D autoencoder | 0.769 | 0.429 | 0.144 | 0.818 | 0.912 |
| Per-experiment, thermal detrend | LSTM autoencoder | 0.769 | 0.450 | 0.131 | 0.820 | 0.971 |
| Pooled + per-stream baseline (deployable) | Conv1D autoencoder, q = 0.99 | 0.476 | **0.031** | 0.679 | 0.817 | 0.529 |
| Pooled + per-stream baseline | Conv1D autoencoder, q = 0.95 | 0.697 | 0.073 | 0.431 | 0.817 | 0.765 |
| Pooled + per-stream baseline | Isolation Forest | 0.100 | 0.009 | 0.947 | 0.755 | 0.353 |

What the numbers say:

1. **Drift between recording days is the main problem.** Normal readings in the fault
   experiments sit up to 38 standard deviations away from the fault-free reference day (see
   the [EDA](docs/eda/README.md)). A model trained on that day therefore flags almost
   everything: FAR 0.84–0.89 and ROC-AUC barely above chance. Its F1 still looks acceptable
   (0.54), because a third of SKAB's points are anomalous and flagging everything is
   rewarded.
2. **Slow thermal drift inside a recording matters too.** Removing a causal 120 s rolling
   mean from the two temperature sensors halves the z-score's false alarm rate (0.611 →
   0.321) for the same F1.
3. **A deployable model needs a per-stream baseline.** One model serves every stream and
   standardises each one against its own first 400 s. On the remaining, unseen data it gets
   ROC-AUC 0.82 with 2–7 % false alarms. Recall depends on the threshold quantile, and the
   q = 0.95 / 0.99 / 0.999 rows trace that trade-off. The thresholds are reported as a
   sensitivity analysis, not tuned on the test labels.
4. **The deep models are not a free win.** With the same preprocessing, the autoencoders
   rank anomalies about as well as a well-preprocessed z-score (ROC-AUC 0.82 vs 0.81). On the
   simulator they win on F1 (0.76 vs 0.72) at a higher false alarm rate. Isolation Forest is
   the weakest detector in every setting.

The detrend window (120 s) was chosen among 60/120/300 s while looking at the
per-experiment results. That is disclosed here, and the choice is not sensitive: F1 moves
by at most ±0.015 across those values. All runs are CPU-only and the whole 20-run matrix
takes about 3 minutes on a laptop.

## Architecture

```mermaid
flowchart LR
    subgraph Data
        SKAB[(SKAB CSVs<br/>pinned commit,<br/>SHA-256 verified)]
        SIM[Plant simulator<br/>6 fault types]
    end
    subgraph Training["Training (iad experiment / iad train)"]
        CFG[YAML experiment<br/>config] --> RUN[run_experiment]
        RUN --> PIPE[AnomalyPipeline<br/>detrend → scale → detector<br/>→ quantile threshold]
        PIPE --> EVAL[Evaluation<br/>F1, FAR, MAR, AUC,<br/>delay, events]
        EVAL --> RUNS[(runs/*/metrics.json)]
        RUNS --> REP[iad report<br/>docs/experiments.md]
        PIPE --> BUNDLE[(Model bundle<br/>manifest + SHA-256<br/>+ HMAC signature)]
    end
    subgraph Serving
        API[FastAPI scoring API<br/>X-API-Key, size limits,<br/>validated readings]
        DASH[Streamlit dashboard]
    end
    SKAB --> RUN
    SIM --> RUN
    BUNDLE -->|verified on load| API
    BUNDLE -->|verified on load| DASH
    DASH -->|X-API-Key| API
    RUNS --> DASH
```

| Layer | Module | Responsibility |
|---|---|---|
| Data | `iad.data.skab`, `iad.data.simulator`, `iad.data.schema` | Download and verify SKAB; simulate the plant; validate frames (sensors present, finite, time-ordered) |
| Preprocessing | `iad.data.preprocessing` | Causal detrending, standardisation, sliding windows that never span two recordings |
| Models | `iad.models` | `zscore`, `isolation_forest`, `conv_autoencoder`, `lstm_autoencoder` behind one `Detector` interface |
| Pipeline | `iad.pipeline`, `iad.thresholds` | Fit on normal data, calibrate the threshold on held-out normal data, per-stream baseline mode |
| Evaluation | `iad.evaluation`, `iad.experiments` | Point and event metrics micro-averaged over recordings; the three protocols; reports |
| Bundles | `iad.bundle` | Atomic save, checksums, signatures, safe loading |
| Serving | `iad.api`, `iad.dashboard` | Scoring API and dashboard |

More detail: [docs/architecture.md](docs/architecture.md) ·
[docs/methodology.md](docs/methodology.md) · [docs/api.md](docs/api.md).

## Quick start

### With Docker (API + dashboard)

```bash
cp .env.docker.example .env
# Replace the placeholders. Generate each key with:
#   python -c "import secrets; print(secrets.token_urlsafe(32))"
docker compose up -d --build
```

A one-shot `trainer` service fits the deployable models, signs them and exits. Then `api`
(<http://127.0.0.1:8000/docs>) and `dashboard` (<http://127.0.0.1:8501>) start. With the
default `IAD_DEPLOY_DATASET=simulator` the stack runs offline. Set it to `skab` to download
the real dataset and train on it.

### Locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

iad data download                                     # SKAB, 4.4 MB, checksum-verified
iad experiment run configs/experiments                # the full matrix (~3 min on CPU)
iad report                                            # docs/experiments.md + leaderboard.json
iad train configs/deploy/skab                         # deployable bundles in models/
iad serve                                             # API on http://127.0.0.1:8000
iad dashboard                                         # dashboard on http://127.0.0.1:8501
```

Every command also works without the download: the simulator configs
(`configs/experiments/simulator-*`, `configs/deploy/simulator`) need no data.

## Scoring API

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/models/simulator-conv-ae/score \
  -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d @readings.json
```

The response for a simulated valve closure (1,200 readings), from a local run on Windows. The
Linux CI smoke test of the same request flagged 448 readings in 15 events: autoencoder scores
differ slightly across platforms, so readings near the threshold can flip.

```jsonc
{
  "model": "simulator-conv-ae", "kind": "conv_autoencoder", "window": 30, "threshold": 0.5096,
  "summary": { "points": 1200, "scored": 1171, "anomalies": 457, "events": 17 },
  "events": [ { "start": "2026-01-06T08:00:29", "end": "2026-01-06T08:00:36", "points": 8,
                "max_score": 0.655 }, … ],
  "points": [ { "timestamp": "…", "score": null, "is_anomaly": false }, … ]
}
```

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | – | Liveness |
| GET | `/ready` | – | 200 when at least one model is loaded, 503 otherwise; lists rejected bundles |
| GET | `/api/v1/models` | key | Loaded models with threshold, window, signature status and evaluation metrics |
| GET | `/api/v1/models/{name}` | key | Parameters and training report |
| POST | `/api/v1/models/{name}/score` | key | Scores per reading, alarm flags and alarm events |

The full reference, including the error codes and limits, is in [docs/api.md](docs/api.md).
FastAPI also serves the OpenAPI UI at `/docs`.

## Dashboard

| Overview | Experiments |
|---|---|
| ![Overview](docs/images/overview.png) | ![Experiments](docs/images/experiments.png) |

| Explore data | Detection explorer |
|---|---|
| ![Explore data](docs/images/explore.png) | ![Detection explorer](docs/images/detection.png) |

The dashboard has five pages:

- **Overview**: the deployed models.
- **Explore data**: signals with labelled anomalies, and normal vs anomalous distributions.
- **Experiments**: leaderboard per dataset and protocol, results per fault group, training
  curves.
- **Detection explorer**: scores, threshold, alarms and per-recording metrics for any model.
- **Score your data**: CSV upload, scored locally or through the API.

Pages are deep-linkable (`?page=Detection+explorer`).

## Experiments and reproducibility

- Each experiment is one YAML file: dataset, protocol, model and hyperparameters,
  preprocessing, threshold quantile and seed. The configs are validated with pydantic and
  unknown keys are rejected.
- `runs/<name>/metrics.json` records the metrics and the oracle ceiling. It also stores
  per-group and per-recording results, the training history and the exact library versions.
- Seeds fix NumPy, scikit-learn and PyTorch. Re-running `skab-pe-conv-ae` and
  `skab-baseline-lstm-ae` reproduced their metrics exactly on the same machine.
- [docs/eda/](docs/eda/README.md) is generated by `iad eda` and
  [docs/experiments.md](docs/experiments.md) by `iad report`. Neither is edited by hand.

## Security

| Concern | Control |
|---|---|
| Authentication | `X-API-Key` compared in constant time. Keys must have ≥ 24 characters and are mandatory when `IAD_ENVIRONMENT=production` (start-up fails otherwise). Keys are `SecretStr` and never logged. |
| Model integrity | SHA-256 per bundle file; HMAC-SHA256 signature over the manifest when `IAD_MODEL_SIGNING_KEY` is set. Unsigned, tampered or path-escaping bundles are refused and reported by `/ready`. |
| Unsafe deserialisation | PyTorch weights use `torch.load(weights_only=True)`. Joblib (pickle) files are opened only after their checksum and signature are verified. |
| Input validation | Readings are strict: no unknown fields, finite numbers only, increasing timestamps. Row cap (`IAD_MAX_ROWS`) and a body-size cap checked before parsing. |
| Error handling | Structured `{detail, code}` errors. Unexpected exceptions return a generic 500 without internals. |
| Container | Non-root user (uid 10001). The API runs on a read-only filesystem with read-only models and `no-new-privileges`. Ports bind to 127.0.0.1. |
| Supply chain | `pip-audit` in CI (PyTorch audited by its public version); SKAB pinned to a commit with per-file hashes. |
| Secrets | Only `.env.example` / `.env.docker.example` with placeholders are committed. CI generates throwaway keys and masks them. |

## Testing and quality

- **133 tests, 96 % branch coverage** (from a clean clone), gated at 90 % in CI. Coverage measures the dashboard
  script too. Streamlit runs it as `__main__`, so coverage is configured by source path
  rather than package name.
- The suite covers:
  - the SKAB loader against a fake fetcher (tampering, re-download, ordering);
  - each fault of the simulator and every detector on a clear fault, with save/load
    equivalence;
  - metrics computed by hand;
  - bundle tampering and signatures;
  - all three protocols;
  - the API (auth, limits, every validation error, unloadable bundles, 500 handling);
  - every dashboard page via Streamlit `AppTest`;
  - the CLI and settings.
- Ruff (including security and pytest rules), `ruff format`, and mypy in strict mode.
- The CI [workflow](.github/workflows/ci.yml) runs lint, types and audit, then tests and a
  CLI run end to end. Last, it builds the image and starts the compose stack, then
  smoke-tests it:
  - training succeeded and both bundles are signed;
  - 401 without a key;
  - a simulated valve closure scores with alarms;
  - containers run as non-root and the API cannot write to its filesystem;
  - the dashboard reaches the API with its own key.

## Limitations

- **Stuck sensors are not detected.** In the simulator, a pressure sensor frozen at a
  plausible value is missed by both autoencoders (event recall 0) and caught only
  intermittently by the z-score and Isolation Forest. Reconstruction error and window
  statistics look for unusual values, not missing variability. A dedicated rule (variance or
  flat-line detection) would be the right tool.
- **Alarms are not debounced.** The API returns every run of consecutive flagged points as
  an event, so a noisy stretch can produce many short events. A production deployment would
  add a minimum duration or a merge gap. The metric *false alarms per hour* in the report
  makes this cost visible.
- **The per-stream baseline needs 400 s of normal operation** at the start of every stream.
  Scoring requests shorter than that are rejected with 422, and faults that are already
  present at start-up become part of the baseline.
- **SKAB is small and from a single testbed.** The results show how the methods behave on
  that plant, not across industrial equipment in general. They are not directly comparable
  with the SKAB leaderboard, which uses its own scoring rules.
- **CPU-only and offline.** Models are retrained in batch. There is no streaming ingestion,
  drift monitoring or automatic retraining.

## Project structure

```
├── configs/
│   ├── experiments/      # 20 experiment configs (the results above)
│   └── deploy/           # configs for the deployable bundles (simulator, skab)
├── docs/                 # architecture, methodology, API, generated EDA and experiment report
├── src/iad/
│   ├── data/             # SKAB loader, simulator, schema, preprocessing
│   ├── models/           # z-score, Isolation Forest, Conv1D / LSTM autoencoders
│   ├── api/              # FastAPI app and schemas
│   ├── dashboard/        # Streamlit app, charts, services
│   ├── pipeline.py       # detrend → scale → detector → threshold
│   ├── bundle.py         # signed, checksummed model bundles
│   ├── evaluation.py     # point and event metrics
│   ├── experiments.py    # protocols, runs and reports
│   └── cli.py            # the `iad` command
├── tests/
├── Dockerfile · compose.yaml
└── .github/workflows/ci.yml
```

## Data licence

SKAB is © its authors, released under GPL-3.0 at <https://github.com/waico/SKAB>. This
repository contains no SKAB data. `iad data download` fetches it from a pinned commit for
local use. The code in this repository is released under the [MIT License](LICENSE).
