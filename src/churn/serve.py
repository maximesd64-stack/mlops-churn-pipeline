"""Prediction API.

Run with: ``uvicorn churn.serve:create_app --factory``
"""

from __future__ import annotations

import os
import threading
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn import __version__
from churn.drift import drift_report, overall_status
from churn.registry import LoadedModel, ModelRegistry, RegistryError
from churn.validation import FEATURE_COLUMNS


class Customer(BaseModel):
    customer_id: str = Field(min_length=1, max_length=64)
    tenure_months: int = Field(ge=0, le=120)
    contract: Literal["month_to_month", "one_year", "two_year"]
    monthly_charges: float = Field(ge=0, le=500)
    total_charges: float | None = Field(default=None, ge=0)
    internet_service: Literal["dsl", "fiber", "none"]
    payment_method: Literal["card", "bank_transfer", "electronic_check", "paper_check"]
    support_calls_90d: int = Field(ge=0, le=100)
    num_products: int = Field(ge=1, le=10)
    paperless_billing: bool
    senior: bool


class Batch(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=5000)


class Prediction(BaseModel):
    customer_id: str
    churn_probability: float
    will_churn: bool
    risk: Literal["low", "medium", "high"]


class PredictResponse(BaseModel):
    model_version: int
    threshold: float
    predictions: list[Prediction]


class FeatureDriftOut(BaseModel):
    feature: str
    psi: float
    status: str


class DriftResponse(BaseModel):
    model_version: int
    status: str
    features: list[FeatureDriftOut]


def _frame(batch: Batch) -> pd.DataFrame:
    df = pd.DataFrame([c.model_dump() for c in batch.customers])
    df[["paperless_billing", "senior"]] = df[["paperless_billing", "senior"]].astype(int)
    df["total_charges"] = df["total_charges"].astype(float)
    return df


def _risk(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "high"
    return "medium" if probability >= threshold / 2 else "low"


def create_app(registry: ModelRegistry | None = None) -> FastAPI:
    if registry is None:
        root = os.environ.get("CHURN_REGISTRY_DIR", "artifacts/registry")
        registry = ModelRegistry(root, os.environ.get("CHURN_MODEL_NAME", "churn"))
    app = FastAPI(title="churn-mlops", version=__version__)
    state: dict[str, LoadedModel | None] = {"current": None}
    lock = threading.Lock()

    def load() -> LoadedModel | None:
        with lock:
            try:
                state["current"] = registry.load()
            except RegistryError:
                state["current"] = None
            return state["current"]

    load()

    def current() -> LoadedModel:
        loaded = state["current"]
        if loaded is None:
            raise HTTPException(503, "no model in production")
        return loaded

    @app.get("/health")
    def health() -> dict[str, object]:
        loaded = state["current"]
        return {"status": "ok", "model_version": loaded.version if loaded else None}

    @app.get("/model")
    def model_info() -> dict[str, object]:
        loaded = current()
        meta = loaded.metadata
        return {
            "version": loaded.version,
            "model_type": meta["model_type"],
            "threshold": meta["threshold"],
            "test_metrics": meta["test_metrics"],
            "top_features": meta["importances"][:5],
            "created_at": meta["created_at"],
        }

    @app.post("/reload")
    def reload() -> dict[str, object]:
        loaded = load()
        return {"model_version": loaded.version if loaded else None}

    @app.post("/predict", response_model=PredictResponse)
    def predict(batch: Batch) -> PredictResponse:
        loaded = current()
        threshold = float(loaded.metadata["threshold"])
        df = _frame(batch)
        probabilities = loaded.model.predict_proba(df[FEATURE_COLUMNS])[:, 1]
        return PredictResponse(
            model_version=loaded.version,
            threshold=threshold,
            predictions=[
                Prediction(
                    customer_id=cid,
                    churn_probability=round(float(p), 4),
                    will_churn=bool(p >= threshold),
                    risk=_risk(float(p), threshold),
                )
                for cid, p in zip(df["customer_id"], probabilities, strict=True)
            ],
        )

    @app.post("/drift", response_model=DriftResponse)
    def drift(batch: Batch) -> DriftResponse:
        loaded = current()
        report = drift_report(loaded.metadata["drift_reference"], _frame(batch))
        return DriftResponse(
            model_version=loaded.version,
            status=overall_status(report),
            features=[FeatureDriftOut(**vars(d)) for d in report],
        )

    return app
