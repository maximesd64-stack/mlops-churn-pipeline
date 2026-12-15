"""Data drift monitoring with the Population Stability Index (PSI).

A *reference profile* (quantile bins for numeric features, frequencies for
categorical ones) is computed at training time and stored with the model, so
monitoring a new batch never needs the training data.

PSI = sum((actual% - expected%) * ln(actual% / expected%))
Common reading: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from churn.features import CATEGORICAL

WARN_THRESHOLD = 0.1
ALERT_THRESHOLD = 0.25
_EPS = 1e-4


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    status: str  # "ok" | "warn" | "alert"


def _status(psi: float) -> str:
    if psi >= ALERT_THRESHOLD:
        return "alert"
    return "warn" if psi >= WARN_THRESHOLD else "ok"


def _numeric_proportions(values: pd.Series, edges: list[float]) -> np.ndarray:
    present = values.dropna().to_numpy(dtype=float)
    counts = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
    # Last bucket counts missing values, so a rise in nulls is detected too.
    counts = np.append(counts, values.isna().sum())
    return counts / max(len(values), 1)


def _categorical_proportions(values: pd.Series, categories: list[str]) -> np.ndarray:
    counts = values.value_counts()
    known = np.array([counts.get(c, 0) for c in categories], dtype=float)
    other = len(values) - known.sum()
    return np.append(known, other) / max(len(values), 1)


def build_reference(df: pd.DataFrame, features: list[str], bins: int = 10) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for feature in features:
        values = df[feature]
        if feature in CATEGORICAL:
            categories = sorted(map(str, values.dropna().unique()))
            proportions = _categorical_proportions(values.astype(str), categories)
            profile[feature] = {
                "kind": "categorical",
                "categories": categories,
                "proportions": proportions.tolist(),
            }
        else:
            quantiles = np.quantile(values.dropna(), np.linspace(0, 1, bins + 1)[1:-1])
            edges = sorted(set(float(q) for q in quantiles))
            profile[feature] = {
                "kind": "numeric",
                "edges": edges,
                "proportions": _numeric_proportions(values, edges).tolist(),
            }
    return profile


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    actual = np.clip(np.asarray(actual, dtype=float), _EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_report(reference: dict[str, Any], df: pd.DataFrame) -> list[FeatureDrift]:
    results = []
    for feature, ref in reference.items():
        if ref["kind"] == "categorical":
            actual = _categorical_proportions(df[feature].astype(str), ref["categories"])
        else:
            actual = _numeric_proportions(pd.to_numeric(df[feature]), ref["edges"])
        value = psi(np.array(ref["proportions"]), actual)
        results.append(FeatureDrift(feature, round(value, 4), _status(value)))
    return sorted(results, key=lambda d: -d.psi)


def overall_status(report: list[FeatureDrift]) -> str:
    statuses = {d.status for d in report}
    for level in ("alert", "warn"):
        if level in statuses:
            return level
    return "ok"
