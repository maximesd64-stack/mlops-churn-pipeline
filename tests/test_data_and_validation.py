import numpy as np
import pytest

from churn.config import load_config
from churn.data import generate_customers
from churn.features import add_features
from churn.validation import validate


def test_generator_is_deterministic_and_realistic():
    a = generate_customers(2000, seed=1)
    b = generate_customers(2000, seed=1)
    assert a.equals(b)
    assert 0.15 < a["churn"].mean() < 0.40
    assert a["customer_id"].is_unique


def test_drift_shifts_prices_and_contracts():
    base = generate_customers(5000, seed=3)
    drifted = generate_customers(5000, seed=3, drift=True)
    assert drifted["monthly_charges"].mean() > base["monthly_charges"].mean() + 5
    month_to_month = (drifted["contract"] == "month_to_month").mean()
    assert month_to_month > (base["contract"] == "month_to_month").mean()


def test_clean_data_is_valid(customers):
    report = validate(customers)
    assert report.ok, report.errors


def test_validation_catches_broken_data(customers):
    broken = customers.head(100).copy()
    broken.loc[0, "contract"] = "lifetime"
    broken.loc[1, "monthly_charges"] = -5
    broken.loc[2, "customer_id"] = broken.loc[3, "customer_id"]
    broken.loc[4, "tenure_months"] = np.nan
    errors = " | ".join(validate(broken).errors)
    for expected in ("contract", "monthly_charges", "duplicated", "tenure_months"):
        assert expected in errors


def test_validation_reports_missing_columns(customers):
    report = validate(customers.drop(columns=["contract"]))
    assert not report.ok and "missing columns" in report.errors[0]


def test_engineered_features_handle_new_customers(customers):
    new = customers[customers["tenure_months"] == 0].head(5)
    assert len(new) > 0
    out = add_features(new)
    assert out["avg_monthly_spend"].notna().all()
    assert (out["is_new_customer"] == 1).all()


def test_config_file_is_loaded(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('model_name = "x"\n[train]\ncv_folds = 3\nmodels = ["random_forest"]\n')
    config = load_config(path)
    assert config.model_name == "x"
    assert config.train.models == ("random_forest",)
    with pytest.raises(ValueError):
        path.write_text("[train]\nfolds = 3\n")
        load_config(path)
