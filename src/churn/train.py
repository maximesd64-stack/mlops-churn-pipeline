"""Training: validate, compare models by cross-validation, pick a cost-optimal
threshold, evaluate on a held-out test set, register and maybe promote."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from churn.config import Config
from churn.drift import build_reference
from churn.features import build_model
from churn.registry import ModelRegistry
from churn.validation import FEATURE_COLUMNS, TARGET, DataValidationError, validate

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainResult:
    version: int
    promoted: bool
    best_model: str
    cv_scores: dict[str, dict[str, float]]
    test_metrics: dict[str, float]
    threshold: float
    importances: list[tuple[str, float]]


def expected_cost(y: np.ndarray, proba: np.ndarray, threshold: float, c_fn: float, c_fp: float):
    flagged = proba >= threshold
    missed = (~flagged) & (y == 1)
    wasted = flagged & (y == 0)
    return float((c_fn * missed.sum() + c_fp * wasted.sum()) / len(y))


def optimal_threshold(y: np.ndarray, proba: np.ndarray, c_fn: float, c_fp: float) -> float:
    """Threshold minimising the expected cost per customer."""
    grid = np.round(np.linspace(0.01, 0.99, 99), 2)
    costs = [expected_cost(y, proba, t, c_fn, c_fp) for t in grid]
    return float(grid[int(np.argmin(costs))])


def _log_run(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _data_fingerprint(df: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def train(df: pd.DataFrame, config: Config) -> TrainResult:
    report = validate(df)
    if not report.ok:
        raise DataValidationError(report)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET].astype(int).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.train.test_size, stratify=y, random_state=config.train.seed
    )
    cv = StratifiedKFold(config.train.cv_folds, shuffle=True, random_state=config.train.seed)
    c_fn, c_fp = config.cost.false_negative, config.cost.false_positive
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")

    # 1. Model selection on out-of-fold predictions (the test set stays untouched).
    cv_scores: dict[str, dict[str, float]] = {}
    oof_predictions: dict[str, np.ndarray] = {}
    for name in config.train.models:
        oof = cross_val_predict(
            build_model(name, config.train.seed), X_train, y_train, cv=cv, method="predict_proba"
        )[:, 1]
        fold_auc = [roc_auc_score(y_train[idx], oof[idx]) for _, idx in cv.split(X_train, y_train)]
        cv_scores[name] = {
            "roc_auc_mean": round(float(np.mean(fold_auc)), 4),
            "roc_auc_std": round(float(np.std(fold_auc)), 4),
            "pr_auc": round(float(average_precision_score(y_train, oof)), 4),
        }
        oof_predictions[name] = oof
        _log_run(config.runs_file, {"run_id": run_id, "model": name, "cv": cv_scores[name]})
        log.info("%-24s CV ROC-AUC %.4f ± %.4f", name, *list(cv_scores[name].values())[:2])

    best = max(cv_scores, key=lambda n: cv_scores[n]["roc_auc_mean"])

    # 2. Decision threshold from out-of-fold predictions, using business costs.
    threshold = optimal_threshold(y_train, oof_predictions[best], c_fn, c_fp)

    # 3. Final fit and a single, honest evaluation on the held-out test set.
    model = build_model(best, config.train.seed).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    predicted = proba >= threshold
    cost = expected_cost(y_test, proba, threshold, c_fn, c_fp)
    cost_no_model = float(c_fn * y_test.mean())  # nobody is contacted
    test_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "brier": round(float(brier_score_loss(y_test, proba)), 4),
        "precision": round(float(precision_score(y_test, predicted)), 4),
        "recall": round(float(recall_score(y_test, predicted)), 4),
        "f1": round(float(f1_score(y_test, predicted)), 4),
        "cost_per_customer": round(cost, 2),
        "cost_per_customer_without_model": round(cost_no_model, 2),
        "churn_rate": round(float(y_test.mean()), 4),
    }

    # 4. Explainability: which raw inputs the model relies on.
    importance = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=config.train.seed
    )
    importances = sorted(
        zip(FEATURE_COLUMNS, importance.importances_mean.round(4).tolist(), strict=True),
        key=lambda item: -item[1],
    )

    # 5. Register with everything needed to serve and monitor it.
    registry = ModelRegistry(config.registry_dir, config.model_name)
    metadata = {
        "run_id": run_id,
        "model_type": best,
        "features": FEATURE_COLUMNS,
        "threshold": threshold,
        "costs": {"false_negative": c_fn, "false_positive": c_fp},
        "cv_scores": cv_scores,
        "test_metrics": test_metrics,
        "importances": importances,
        "training_rows": len(X_train),
        "data_fingerprint": _data_fingerprint(df),
        "drift_reference": build_reference(X_train, FEATURE_COLUMNS),
    }
    version = registry.register(model, metadata)
    promoted = registry.maybe_promote(version, "roc_auc", config.promotion_tolerance)
    _log_run(
        config.runs_file,
        {
            "run_id": run_id,
            "selected": best,
            "version": version,
            "promoted": promoted,
            "threshold": threshold,
            "test": test_metrics,
        },
    )
    return TrainResult(version, promoted, best, cv_scores, test_metrics, threshold, importances)
