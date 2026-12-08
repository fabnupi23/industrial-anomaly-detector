# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-08

### Added

- SKAB loader: download from a pinned commit, per-file SHA-256 verification, no data
  redistributed.
- Deterministic pump-loop simulator with six fault types.
- Detectors behind a common interface: z-score baseline, Isolation Forest on window features,
  and Conv1D and LSTM autoencoders (PyTorch).
- `AnomalyPipeline`:
  - causal detrending;
  - fixed or per-stream baseline standardisation;
  - quantile thresholds calibrated on normal data.
- Evaluation of point and event metrics (F1, FAR, MAR, ROC-AUC, PR-AUC, event recall,
  detection delay, false alarms per hour), micro-averaged across recordings.
- Three evaluation protocols (global, per-experiment, pooled), 20 experiment configs and
  generated reports (`docs/experiments.md`, `docs/eda/`).
- Model bundles with SHA-256 checksums, optional HMAC signatures and atomic saves.
- FastAPI scoring service:
  - API keys;
  - body and row limits;
  - strict validation;
  - security headers;
  - structured errors.
- Streamlit dashboard with five deep-linkable pages.
- `iad` command line: `data`, `eda`, `experiment run`, `train`, `report`, `models`, `serve`,
  `dashboard`.
- Docker image and compose stack (trainer → API → dashboard), CI with lint, types, audit,
  tests and a compose smoke test.
