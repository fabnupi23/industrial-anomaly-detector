"""Command-line interface.

iad data download            download and verify SKAB
iad data info                show what is available
iad eda [--dataset skab]     regenerate the EDA report and figures
iad experiment run CONFIG... run experiments (writes runs/<name>/)
iad report                   rebuild docs/experiments.md from runs/
iad train CONFIG...          fit and export deployable bundles (global protocol)
iad models                   list and verify the bundles in the models directory
iad serve                    start the scoring API
iad dashboard                start the Streamlit dashboard
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from iad.config import get_settings
from iad.logs import configure_logging


def _settings_paths(args: argparse.Namespace) -> None:
    settings = get_settings()
    args.data_dir = Path(args.data_dir or settings.data_dir)
    args.runs_dir = Path(args.runs_dir or settings.runs_dir)
    args.models_dir = Path(args.models_dir or settings.models_dir)


def cmd_data(args: argparse.Namespace) -> int:
    from iad.data.skab import SKAB_COMMIT, SKAB_FILES, download_skab, is_downloaded, skab_dir

    if args.action == "download":
        fetched = download_skab(args.data_dir)
        print(
            f"SKAB ready in {skab_dir(args.data_dir)} ({fetched} file(s) downloaded, all verified)"
        )
        return 0
    state = "downloaded" if is_downloaded(args.data_dir) else "not downloaded"
    print(f"SKAB @ {SKAB_COMMIT[:7]}: {len(SKAB_FILES)} files, {state} ({skab_dir(args.data_dir)})")
    print("simulator: always available (generated on demand)")
    return 0


def _dataset(name: str, data_dir: Path):  # type: ignore[no-untyped-def]
    from iad.data.simulator import simulate_dataset
    from iad.data.skab import load_skab

    return load_skab(data_dir) if name == "skab" else simulate_dataset()


def cmd_eda(args: argparse.Namespace) -> int:
    from iad.eda import write_eda

    out = Path(args.out or f"docs/eda/{args.dataset}")
    path = write_eda(_dataset(args.dataset, args.data_dir), out)
    print(f"EDA written to {path}")
    return 0


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"  # ASCII: any console encoding


def _run(args: argparse.Namespace, *, export_only: bool) -> int:
    from iad.experiments import ExperimentConfig, run_experiment

    settings = get_settings()
    key = settings.model_signing_key.get_secret_value() if settings.model_signing_key else None
    paths: list[Path] = []
    for item in args.configs:
        path = Path(item)
        paths.extend(sorted(path.glob("*.yaml")) if path.is_dir() else [path])
    if not paths:
        print("no experiment configs found", file=sys.stderr)
        return 2
    for path in paths:
        config = ExperimentConfig.from_yaml(path)
        if export_only and not config.export_bundle:
            config = config.model_copy(update={"export_bundle": True})
        print(f"==> {config.name} ({config.dataset}, {config.protocol}, {config.model.kind})")
        summary = run_experiment(
            config,
            data_dir=args.data_dir,
            runs_dir=args.runs_dir,
            models_dir=args.models_dir,
            signing_key=key,
            progress=(lambda msg: print(f"    {msg}")) if args.verbose else None,
        )
        m = summary["metrics"]
        print(
            f"    F1 {_fmt(m['f1'])}  FAR {_fmt(m['far'])}  MAR {_fmt(m['mar'])}  "
            f"ROC-AUC {_fmt(m['roc_auc'])}  ({summary['duration_s']} s)"
        )
        if summary["bundle"]:
            print(f"    bundle: {args.models_dir / summary['bundle']}")
    return 0


def cmd_experiment(args: argparse.Namespace) -> int:
    return _run(args, export_only=False)


def cmd_train(args: argparse.Namespace) -> int:
    return _run(args, export_only=True)


def cmd_report(args: argparse.Namespace) -> int:
    from iad.experiments import write_report

    count = write_report(args.runs_dir, Path(args.out), Path(args.json))
    print(f"report written to {args.out} from {count} run(s)")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    from iad.bundle import BundleError, list_bundles, load_bundle

    settings = get_settings()
    key = settings.model_signing_key.get_secret_value() if settings.model_signing_key else None
    bundles = list_bundles(args.models_dir)
    if not bundles:
        print(f"no bundles in {args.models_dir}")
        return 1
    status = 0
    for directory in bundles:
        try:
            pipeline, manifest = load_bundle(directory, signing_key=key)
        except BundleError as exc:
            print(f"FAIL {directory.name}: {exc}")
            status = 1
            continue
        signed = "signed" if "signature" in manifest else "unsigned"
        print(
            f"OK   {manifest['name']}: {manifest['kind']}, window {pipeline.window}, "
            f"threshold {pipeline.threshold:.4g} (q={pipeline.quantile}), {signed}"
        )
    return status


def cmd_serve(args: argparse.Namespace) -> int:  # pragma: no cover - starts a server
    import uvicorn

    uvicorn.run(
        "iad.api.app:create_app", factory=True, host=args.host, port=args.port, proxy_headers=True
    )
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:  # pragma: no cover - starts a server
    app = Path(__file__).parent / "dashboard" / "app.py"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.port",
        str(args.port),
        "--server.address",
        args.host,
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    return subprocess.call(command)  # noqa: S603 - fixed argv, no shell


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="iad", description="Industrial Anomaly Detector")
    parser.add_argument("--data-dir")
    parser.add_argument("--runs-dir")
    parser.add_argument("--models-dir")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("data", help="download or inspect datasets")
    data.add_argument("action", choices=["download", "info"])
    data.set_defaults(func=cmd_data)

    eda = sub.add_parser("eda", help="regenerate the EDA report")
    eda.add_argument("--dataset", choices=["skab", "simulator"], default="skab")
    eda.add_argument("--out")
    eda.set_defaults(func=cmd_eda)

    experiment = sub.add_parser("experiment", help="run experiments")
    experiment_sub = experiment.add_subparsers(dest="action", required=True)
    run = experiment_sub.add_parser("run", help="run one or more configs (files or folders)")
    run.add_argument("configs", nargs="+")
    run.set_defaults(func=cmd_experiment)

    train = sub.add_parser("train", help="fit and export deployable bundles")
    train.add_argument("configs", nargs="+")
    train.set_defaults(func=cmd_train)

    report = sub.add_parser("report", help="rebuild the experiments report")
    report.add_argument("--out", default="docs/experiments.md")
    report.add_argument("--json", default="docs/results/leaderboard.json")
    report.set_defaults(func=cmd_report)

    models = sub.add_parser("models", help="list and verify model bundles")
    models.set_defaults(func=cmd_models)

    serve = sub.add_parser("serve", help="start the scoring API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)

    dashboard = sub.add_parser("dashboard", help="start the Streamlit dashboard")
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8501)
    dashboard.set_defaults(func=cmd_dashboard)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, json_lines=False)
    _settings_paths(args)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
