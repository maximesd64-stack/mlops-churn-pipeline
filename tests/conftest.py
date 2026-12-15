import pytest

from churn.config import Config, CostConfig, TrainConfig
from churn.data import generate_customers
from churn.train import train


@pytest.fixture(scope="session")
def customers():
    return generate_customers(4000, seed=7)


def fast_config(tmp_path) -> Config:
    return Config(
        artifacts_dir=tmp_path,
        train=TrainConfig(cv_folds=3, models=("logistic_regression", "hist_gradient_boosting")),
        cost=CostConfig(false_negative=300.0, false_positive=40.0),
    )


@pytest.fixture(scope="session")
def trained(tmp_path_factory, customers):
    config = fast_config(tmp_path_factory.mktemp("artifacts"))
    return config, train(customers, config)
