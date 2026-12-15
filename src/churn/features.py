"""Feature engineering and model definitions.

Feature engineering lives *inside* the scikit-learn pipeline, so the exact same
code runs at training and at serving time (no training/serving skew).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_calls_90d",
    "num_products",
    "paperless_billing",
    "senior",
]
CATEGORICAL = ["contract", "internet_service", "payment_method"]
ENGINEERED = ["avg_monthly_spend", "charges_per_product", "is_new_customer"]

MODEL_NAMES = ("logistic_regression", "random_forest", "hist_gradient_boosting")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    tenure = out["tenure_months"].clip(lower=1)
    # Customers with no bill yet spend their monthly charge.
    out["avg_monthly_spend"] = (out["total_charges"] / tenure).fillna(out["monthly_charges"])
    out["charges_per_product"] = out["monthly_charges"] / out["num_products"].clip(lower=1)
    out["is_new_customer"] = (out["tenure_months"] < 6).astype(int)
    return out


def build_preprocessor() -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [("num", numeric, NUMERIC + ENGINEERED), ("cat", categorical, CATEGORICAL)]
    )
    return Pipeline([("engineer", FunctionTransformer(add_features)), ("columns", columns)])


def build_estimator(name: str, seed: int = 42):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, C=1.0)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=seed
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, early_stopping=True, random_state=seed
        )
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")


def build_model(name: str, seed: int = 42) -> Pipeline:
    return Pipeline([("features", build_preprocessor()), ("model", build_estimator(name, seed))])
