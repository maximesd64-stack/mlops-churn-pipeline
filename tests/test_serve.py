import typing

from fastapi.testclient import TestClient

from churn.data import CONTRACTS, INTERNET_SERVICES, PAYMENT_METHODS
from churn.registry import ModelRegistry
from churn.serve import Customer, create_app

CUSTOMER = {
    "customer_id": "C-1",
    "tenure_months": 2,
    "contract": "month_to_month",
    "monthly_charges": 95.0,
    "total_charges": 190.0,
    "internet_service": "fiber",
    "payment_method": "electronic_check",
    "support_calls_90d": 5,
    "num_products": 1,
    "paperless_billing": True,
    "senior": False,
}
LOYAL = {
    **CUSTOMER,
    "customer_id": "C-2",
    "tenure_months": 60,
    "contract": "two_year",
    "total_charges": 3000.0,
    "payment_method": "bank_transfer",
    "support_calls_90d": 0,
    "num_products": 4,
}


def client_for(config):
    return TestClient(create_app(ModelRegistry(config.registry_dir, config.model_name)))


def test_api_categories_match_the_data_contract():
    hints = typing.get_type_hints(Customer)
    assert typing.get_args(hints["contract"]) == CONTRACTS
    assert typing.get_args(hints["internet_service"]) == INTERNET_SERVICES
    assert typing.get_args(hints["payment_method"]) == PAYMENT_METHODS


def test_predict_ranks_risky_customer_above_loyal_one(trained):
    config, result = trained
    client = client_for(config)
    response = client.post("/predict", json={"customers": [CUSTOMER, LOYAL]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == result.version
    risky, loyal = body["predictions"]
    assert risky["churn_probability"] > loyal["churn_probability"]
    assert risky["risk"] == "high" and risky["will_churn"]


def test_new_customer_without_bill(trained):
    config, _ = trained
    new = {**CUSTOMER, "tenure_months": 0, "total_charges": None}
    assert client_for(config).post("/predict", json={"customers": [new]}).status_code == 200


def test_invalid_input_is_rejected(trained):
    config, _ = trained
    bad = {**CUSTOMER, "contract": "lifetime"}
    assert client_for(config).post("/predict", json={"customers": [bad]}).status_code == 422
    assert client_for(config).post("/predict", json={"customers": []}).status_code == 422


def test_model_info_and_drift(trained):
    config, _ = trained
    client = client_for(config)
    info = client.get("/model").json()
    assert info["version"] == 1 and 0 < info["threshold"] < 1
    drift = client.post("/drift", json={"customers": [CUSTOMER, LOYAL] * 20}).json()
    assert drift["status"] in ("ok", "warn", "alert")
    assert {f["feature"] for f in drift["features"]} >= {"contract", "monthly_charges"}


def test_without_model_the_api_returns_503(tmp_path):
    client = TestClient(create_app(ModelRegistry(tmp_path)))
    assert client.get("/health").json() == {"status": "ok", "model_version": None}
    assert client.post("/predict", json={"customers": [CUSTOMER]}).status_code == 503
