"""Synthetic telecom customer data with a known churn mechanism.

The generator makes the project runnable anywhere without downloading a dataset,
and because the true drivers of churn are known, it is possible to check that the
model and its feature importances recover them. ``drift=True`` simulates a later
population (price increase, more month-to-month contracts) for monitoring demos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTRACTS = ("month_to_month", "one_year", "two_year")
INTERNET_SERVICES = ("dsl", "fiber", "none")
PAYMENT_METHODS = ("card", "bank_transfer", "electronic_check", "paper_check")

_BASE_PRICE = {"dsl": 50.0, "fiber": 80.0, "none": 25.0}


def generate_customers(n: int, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)

    contract_mix = [0.70, 0.18, 0.12] if drift else [0.55, 0.25, 0.20]
    contract = rng.choice(CONTRACTS, n, p=contract_mix)
    tenure = np.where(
        contract == "month_to_month", rng.gamma(1.5, 10.0, n), rng.gamma(3.0, 12.0, n)
    )
    tenure = tenure.clip(0, 72).round().astype(int)

    internet = rng.choice(INTERNET_SERVICES, n, p=[0.35, 0.45, 0.20])
    price_shift = 8.0 if drift else 0.0
    monthly = np.array([_BASE_PRICE[s] for s in internet]) + rng.normal(price_shift, 12.0, n)
    monthly = monthly.clip(18, 130).round(2)

    num_products = rng.integers(1, 6, n)
    payment = rng.choice(PAYMENT_METHODS, n, p=[0.30, 0.25, 0.30, 0.15])
    paperless = (rng.random(n) < 0.6).astype(int)
    senior = (rng.random(n) < 0.16).astype(int)
    support_calls = rng.poisson(np.where(internet == "fiber", 1.6, 1.0))

    total = (tenure * monthly * rng.normal(1.0, 0.05, n)).round(2)
    total = np.where(tenure == 0, np.nan, total)  # new customers have no bill yet

    logit = (
        -1.6
        + 1.3 * (contract == "month_to_month")
        - 1.1 * (contract == "two_year")
        - 0.035 * tenure
        + 0.55 * (internet == "fiber")
        + 0.5 * (payment == "electronic_check")
        + 0.38 * support_calls
        + 0.012 * (monthly - 60)
        - 0.18 * (num_products - 1)
        + 0.3 * senior
        + 0.2 * paperless
    )
    churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    return pd.DataFrame(
        {
            "customer_id": [f"C{seed % 1000:03d}-{i:07d}" for i in range(n)],
            "tenure_months": tenure,
            "contract": contract,
            "monthly_charges": monthly,
            "total_charges": total,
            "internet_service": internet,
            "payment_method": payment,
            "support_calls_90d": support_calls,
            "num_products": num_products,
            "paperless_billing": paperless,
            "senior": senior,
            "churn": churn,
        }
    )
