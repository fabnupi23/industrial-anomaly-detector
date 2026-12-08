# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Checks

CI runs the same commands:

```bash
ruff check . && ruff format --check .
mypy src
pytest --cov=src/iad            # coverage gate: 90 %
pip-audit --skip-editable
```

The test suite needs no network access and no SKAB download. It uses the simulator and
generated fixture files.

## Adding a detector

1. Subclass `iad.models.base.Detector` and implement `fit`, `score_windows`, `params`,
   `save` and `load`. Scores must be higher for more anomalous windows.
2. Register the class in `iad.models.DETECTORS`.
3. Add it to `TINY_PARAMS` in `tests/conftest.py`. The shared tests then check that it ranks
   a clear fault above normal data and that save/load preserves its scores.
4. Add experiment configs under `configs/experiments/`, then run
   `iad experiment run configs/experiments/<new>.yaml` and `iad report`.

## Reporting results

- Never edit `docs/experiments.md` or `docs/eda/` by hand; regenerate them.
- Calibrate thresholds on normal data only.
- If a setting was chosen while looking at test results, say so in
  `docs/methodology.md`.

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`,
`test:`, `ci:`, `refactor:`, `chore:`.
