"""Command line: ``churn generate | validate | train | models | promote | drift | serve``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from churn.config import load_config
from churn.data import generate_customers
from churn.drift import drift_report, overall_status
from churn.registry import ModelRegistry
from churn.validation import DataValidationError, validate


def _generate(args, config) -> int:
    rows = args.rows or config.data.n_rows
    seed = args.seed if args.seed is not None else config.data.seed
    df = generate_customers(rows, seed=seed, drift=args.drift)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} rows written to {args.out} (churn rate {df['churn'].mean():.1%})")
    return 0


def _validate(args, config) -> int:
    report = validate(pd.read_csv(args.file), require_target=not args.no_target)
    for error in report.errors:
        print(f"ERROR   {error}")
    for warning in report.warnings:
        print(f"WARNING {warning}")
    print(f"{report.n_rows} rows: {'valid' if report.ok else 'INVALID'}")
    return 0 if report.ok else 1


def _train(args, config) -> int:
    from churn.train import train  # scikit-learn import is slow; only when needed

    try:
        result = train(pd.read_csv(args.file), config)
    except DataValidationError as exc:
        print(f"Training aborted, invalid data: {exc}", file=sys.stderr)
        return 1
    print("\nCross-validation (ROC-AUC):")
    for name, scores in result.cv_scores.items():
        marker = "  <- selected" if name == result.best_model else ""
        print(f"  {name:<24} {scores['roc_auc_mean']:.4f} ± {scores['roc_auc_std']:.4f}{marker}")
    print(f"\nDecision threshold (cost-optimal): {result.threshold}")
    print("Test set:")
    for key, value in result.test_metrics.items():
        print(f"  {key:<34} {value}")
    print("Top features (permutation importance):")
    for feature, value in result.importances[:5]:
        print(f"  {feature:<24} {value:+.4f}")
    status = "promoted to production" if result.promoted else "kept as candidate"
    print(f"\nRegistered version v{result.version}: {status}")
    return 0


def _models(args, config) -> int:
    registry = ModelRegistry(config.registry_dir, config.model_name)
    production = registry.production_version
    for v in registry.versions():
        star = "*" if v["version"] == production else " "
        print(
            f"{star} v{v['version']:<3} {v['created_at']}  {v['model_type']:<24} "
            f"roc_auc={v['metrics'].get('roc_auc')}"
        )
    return 0


def _promote(args, config) -> int:
    ModelRegistry(config.registry_dir, config.model_name).promote(args.version)
    print(f"v{args.version} is now in production")
    return 0


def _drift(args, config) -> int:
    loaded = ModelRegistry(config.registry_dir, config.model_name).load()
    report = drift_report(loaded.metadata["drift_reference"], pd.read_csv(args.file))
    print(f"Drift against training data of v{loaded.version}: {overall_status(report).upper()}")
    for d in report:
        print(f"  {d.feature:<20} PSI={d.psi:<8} {d.status}")
    return 0


def _serve(args, config) -> int:
    import os

    import uvicorn

    os.environ.setdefault("CHURN_REGISTRY_DIR", str(config.registry_dir))
    os.environ.setdefault("CHURN_MODEL_NAME", config.model_name)
    uvicorn.run("churn.serve:create_app", factory=True, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="churn", description=__doc__)
    parser.add_argument("--config", default=None, help="TOML config file")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="write a synthetic dataset to CSV")
    p.add_argument("--rows", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--drift", action="store_true", help="simulate a shifted population")
    p.add_argument("--out", default="data/generated/customers.csv")
    p.set_defaults(func=_generate)

    p = sub.add_parser("validate", help="check a CSV against the data contract")
    p.add_argument("file")
    p.add_argument("--no-target", action="store_true")
    p.set_defaults(func=_validate)

    p = sub.add_parser("train", help="train, evaluate and register a model")
    p.add_argument("file")
    p.set_defaults(func=_train)

    sub.add_parser("models", help="list registered versions").set_defaults(func=_models)

    p = sub.add_parser("promote", help="put a version in production")
    p.add_argument("version", type=int)
    p.set_defaults(func=_promote)

    p = sub.add_parser("drift", help="compare a CSV batch with the training data")
    p.add_argument("file")
    p.set_defaults(func=_drift)

    p = sub.add_parser("serve", help="start the prediction API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args, load_config(args.config))


if __name__ == "__main__":
    raise SystemExit(main())
