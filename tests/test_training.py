import json

import numpy as np
import pytest

from churn.data import generate_customers
from churn.drift import drift_report, overall_status, psi
from churn.registry import IntegrityError, ModelRegistry, RegistryError
from churn.train import expected_cost, optimal_threshold, train
from churn.validation import DataValidationError

from .conftest import fast_config


def test_model_learns_the_signal(trained):
    _, result = trained
    assert result.test_metrics["roc_auc"] > 0.75
    # Using the model must cost less than contacting nobody.
    assert (
        result.test_metrics["cost_per_customer"]
        < result.test_metrics["cost_per_customer_without_model"]
    )
    assert 0 < result.threshold < 0.5  # missing a churner costs more than an offer


def test_importances_recover_true_drivers(trained):
    _, result = trained
    top = [name for name, _ in result.importances[:4]]
    assert "contract" in top or "tenure_months" in top


def test_first_version_goes_to_production_and_runs_are_logged(trained):
    config, result = trained
    registry = ModelRegistry(config.registry_dir, config.model_name)
    assert result.version == 1 and result.promoted
    assert registry.production_version == 1
    runs = [json.loads(line) for line in config.runs_file.read_text().splitlines()]
    assert {r.get("model") for r in runs} >= {"logistic_regression", "hist_gradient_boosting"}


def test_threshold_minimises_cost():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.35, 0.9])
    t = optimal_threshold(y, proba, c_fn=100, c_fp=1)
    assert expected_cost(y, proba, t, 100, 1) == min(
        expected_cost(y, proba, x, 100, 1) for x in np.linspace(0.01, 0.99, 99)
    )
    assert t <= 0.35  # catching both churners is worth a few wasted offers


def test_invalid_data_is_refused(tmp_path, customers):
    broken = customers.copy()
    broken.loc[0, "contract"] = "lifetime"
    with pytest.raises(DataValidationError):
        train(broken, fast_config(tmp_path))


def test_worse_model_is_not_promoted(tmp_path, customers):
    config = fast_config(tmp_path)
    registry = ModelRegistry(config.registry_dir, config.model_name)
    train(customers, config)
    # Labels shuffled: the new model cannot beat the first one.
    noisy = customers.copy()
    noisy["churn"] = np.random.default_rng(0).permutation(noisy["churn"].to_numpy())
    result = train(noisy, config)
    assert result.version == 2 and not result.promoted
    assert registry.production_version == 1


def test_registry_detects_tampering(trained):
    config, _ = trained
    registry = ModelRegistry(config.registry_dir, config.model_name)
    assert registry.load().version == 1
    model_file = config.registry_dir / config.model_name / "v1" / "model.joblib"
    original = model_file.read_bytes()
    try:
        model_file.write_bytes(original + b"tampered")
        with pytest.raises(IntegrityError):
            registry.load()
    finally:
        model_file.write_bytes(original)


def test_registry_without_model(tmp_path):
    with pytest.raises(RegistryError):
        ModelRegistry(tmp_path).load()


def test_psi_is_zero_for_identical_distributions():
    p = np.array([0.2, 0.3, 0.5])
    assert psi(p, p) == pytest.approx(0.0)


def test_drift_is_detected_on_shifted_population(trained):
    config, _ = trained
    reference = (
        ModelRegistry(config.registry_dir, config.model_name).load().metadata["drift_reference"]
    )
    same = drift_report(reference, generate_customers(3000, seed=99))
    assert overall_status(same) == "ok"
    shifted = {d.feature: d for d in drift_report(reference, generate_customers(3000, 99, True))}
    assert shifted["monthly_charges"].status in ("warn", "alert")
    assert shifted["contract"].psi > 0.05
