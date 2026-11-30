from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from app.core.config import settings


SAMPLE_CATALOG: List[Dict[str, str]] = [
    {
        "key": "customer_loan",
        "filename": "customer_loan_risk.csv",
        "name": "Customer Loan Risk Dataset (Synthetic)",
        "description": "Synthetic credit underwriting dataset (600 records) with income, debt-to-income, credit score, missed payments, and loan_default target. Includes seeded missing values, duplicate rows, negative entries, inconsistent casing, and statistical outliers.",
        "source_origin": "Synthetic benchmark generated with reproducible seed (42) for DataGuard AI demonstration.",
        "recommended_target": "loan_default",
    },
    {
        "key": "retail_transactions",
        "filename": "retail_transactions.csv",
        "name": "Retail Transactions Dataset (Synthetic)",
        "description": "Synthetic e-commerce transactions dataset (620 records) with order amount, quantity, discount, shipping days, payment method, and high_risk_transaction target. Includes seeded data quality anomalies and malformed dates.",
        "source_origin": "Synthetic benchmark generated with reproducible seed (42) for DataGuard AI demonstration.",
        "recommended_target": "high_risk_transaction",
    },
    {
        "key": "customer_churn",
        "filename": "customer_churn.csv",
        "name": "Customer Churn Dataset (Synthetic)",
        "description": "Synthetic subscription retention dataset (600 records) with tenure, monthly/total charges, support tickets, satisfaction score, contract type, and churned target. Includes seeded missing charges, duplicates, negative tenure, and label casing inconsistencies.",
        "source_origin": "Synthetic benchmark generated with reproducible seed (42) for DataGuard AI demonstration.",
        "recommended_target": "churned",
    },
]


def ensure_sample_datasets_exist() -> None:
    sample_dir = settings.sample_dir
    sample_dir.mkdir(parents=True, exist_ok=True)
    _generate_customer_loan(sample_dir / "customer_loan_risk.csv")
    _generate_retail_transactions(sample_dir / "retail_transactions.csv")
    _generate_customer_churn(sample_dir / "customer_churn.csv")


def _generate_customer_loan(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    rng = np.random.default_rng(42)
    n = 585
    age = rng.integers(21, 70, size=n).astype(float)
    annual_income = np.round(rng.lognormal(mean=11.05, sigma=0.45, size=n), 2)
    loan_amount = np.round(rng.uniform(4000, 65000, size=n), 2)
    credit_score = np.clip(rng.normal(685, 65, size=n), 420, 845).round(0)
    employment_years = np.clip(rng.normal(7.5, 5.0, size=n), 0, 40).round(1)
    missed_payments = rng.poisson(0.65, size=n).astype(float)
    debt_to_income = np.clip((loan_amount / np.maximum(annual_income, 15000)) * 0.45 + rng.normal(0.18, 0.08, size=n), 0.04, 0.85).round(3)
    interest_rate = np.clip(18.5 - (credit_score - 500) * 0.03 + rng.normal(0, 1.4, size=n), 4.2, 29.5).round(2)
    purposes = rng.choice(["Debt Consolidation", "Home Improvement", "Small Business", "Auto", "Education"], size=n, p=[0.38, 0.22, 0.16, 0.14, 0.10])
    ownership = rng.choice(["Rent", "Mortgage", "Own"], size=n, p=[0.42, 0.44, 0.14])
    dates = pd.date_range("2025-01-01", periods=n, freq="12h").strftime("%Y-%m-%d").tolist()

    # Real signal for loan_default
    logit = (
        -2.1
        + 2.8 * debt_to_income
        + 0.75 * missed_payments
        - 0.014 * (credit_score - 650)
        + 0.09 * (interest_rate - 12.0)
        - 0.000012 * (annual_income - 65000)
        + rng.normal(0, 0.45, size=n)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    loan_default = (prob > 0.5).astype(int)

    df = pd.DataFrame({
        "applicant_id": [f"LN-{10000 + i}" for i in range(n)],
        "age": age,
        "annual_income": annual_income,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "debt_to_income": debt_to_income,
        "credit_score": credit_score,
        "employment_years": employment_years,
        "missed_payments": missed_payments,
        "loan_purpose": purposes,
        "home_ownership": ownership,
        "application_date": dates,
        "loan_default": loan_default,
    })

    # Seed realistic data quality issues
    df.loc[rng.choice(n, 24, replace=False), "annual_income"] = np.nan
    df.loc[rng.choice(n, 18, replace=False), "credit_score"] = np.nan
    df.loc[rng.choice(n, 16, replace=False), "employment_years"] = np.nan
    df.loc[rng.choice(n, 14, replace=False), "home_ownership"] = np.nan

    # Invalid negative rules & out-of-range values
    df.loc[12, "annual_income"] = -42000.0
    df.loc[89, "annual_income"] = -15000.0
    df.loc[45, "age"] = -28.0
    df.loc[154, "age"] = 148.0
    df.loc[205, "credit_score"] = 960.0
    df.loc[311, "missed_payments"] = -2.0

    # Inconsistent casing & whitespace
    df.loc[18, "home_ownership"] = "RENT"
    df.loc[64, "home_ownership"] = " rent "
    df.loc[112, "home_ownership"] = "mortGage"
    df.loc[230, "loan_purpose"] = "debt consolidation"
    df.loc[340, "loan_purpose"] = "  Small Business "

    # Malformed date
    df.loc[77, "application_date"] = "invalid-date"
    df.loc[255, "application_date"] = "2025-13-45"

    # Statistical outliers (multi-feature extreme observations)
    df.loc[33, ["annual_income", "loan_amount", "missed_payments"]] = [485000.0, 290000.0, 7.0]
    df.loc[199, ["annual_income", "loan_amount", "debt_to_income"]] = [12500.0, 180000.0, 0.94]

    # Exact duplicates (15 rows)
    dups = df.iloc[0:15].copy()
    df = pd.concat([df, dups], ignore_index=True)
    df.to_csv(path, index=False)


def _generate_retail_transactions(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    rng = np.random.default_rng(101)
    n = 605
    customer_age = rng.integers(19, 75, size=n).astype(float)
    quantity = rng.integers(1, 10, size=n).astype(float)
    unit_price = rng.lognormal(3.6, 0.7, size=n)
    order_amount = np.round(quantity * unit_price, 2)
    discount_pct = np.round(rng.choice([0, 5, 10, 15, 25, 40], size=n, p=[0.4, 0.2, 0.15, 0.12, 0.08, 0.05]), 1)
    shipping_days = rng.integers(1, 12, size=n).astype(float)
    payment_method = rng.choice(["Credit Card", "Debit Card", "PayPal", "Bank Transfer", "Gift Card"], size=n)
    category = rng.choice(["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports"], size=n)
    region = rng.choice(["North America", "Europe", "Asia Pacific", "Latin America"], size=n)
    dates = pd.date_range("2025-03-01", periods=n, freq="8h").strftime("%Y-%m-%d").tolist()

    logit = (
        -2.4
        + 0.004 * (order_amount - 200)
        + 0.055 * discount_pct
        + 0.18 * (shipping_days - 4)
        + np.where(payment_method == "Gift Card", 1.2, 0.0)
        + rng.normal(0, 0.5, size=n)
    )
    high_risk = (1.0 / (1.0 + np.exp(-logit)) > 0.5).astype(int)

    df = pd.DataFrame({
        "transaction_id": [f"TX-{50000 + i}" for i in range(n)],
        "customer_age": customer_age,
        "order_amount": order_amount,
        "quantity": quantity,
        "discount_pct": discount_pct,
        "shipping_days": shipping_days,
        "payment_method": payment_method,
        "product_category": category,
        "region": region,
        "order_date": dates,
        "high_risk_transaction": high_risk,
    })

    df.loc[rng.choice(n, 22, replace=False), "customer_age"] = np.nan
    df.loc[rng.choice(n, 18, replace=False), "shipping_days"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "payment_method"] = np.nan
    df.loc[15, "quantity"] = -3.0
    df.loc[144, "order_amount"] = -125.50
    df.loc[270, "discount_pct"] = 135.0
    df.loc[51, "order_date"] = "not-a-date"
    df.loc[95, "product_category"] = "electronics "
    df.loc[188, "region"] = "EUROPE"
    df.loc[401, ["order_amount", "quantity", "shipping_days"]] = [14800.0, 48.0, 29.0]

    dups = df.iloc[10:25].copy()
    df = pd.concat([df, dups], ignore_index=True)
    df.to_csv(path, index=False)


def _generate_customer_churn(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    rng = np.random.default_rng(202)
    n = 585
    tenure_months = rng.integers(1, 72, size=n).astype(float)
    monthly_charges = np.round(rng.uniform(25, 135, size=n), 2)
    total_charges = np.round(tenure_months * monthly_charges + rng.normal(0, 25, size=n), 2)
    total_charges = np.maximum(total_charges, monthly_charges)
    support_tickets = rng.poisson(1.4, size=n).astype(float)
    contract_type = rng.choice(["Month-to-Month", "One Year", "Two Year"], size=n, p=[0.52, 0.26, 0.22])
    payment_type = rng.choice(["AutoPay", "Electronic Check", "Credit Card", "Mailed Check"], size=n)
    avg_usage_gb = np.round(rng.lognormal(3.3, 0.65, size=n), 1)
    satisfaction_score = rng.integers(1, 6, size=n).astype(float)
    dates = pd.date_range("2023-01-01", periods=n, freq="D").strftime("%Y-%m-%d").tolist()

    logit = (
        -0.4
        - 0.045 * tenure_months
        + 0.024 * (monthly_charges - 65)
        + 0.45 * support_tickets
        - 0.55 * (satisfaction_score - 3)
        + np.where(contract_type == "Month-to-Month", 1.15, -0.75)
        + rng.normal(0, 0.4, size=n)
    )
    churned = (1.0 / (1.0 + np.exp(-logit)) > 0.5).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{7000 + i}" for i in range(n)],
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_tickets": support_tickets,
        "contract_type": contract_type,
        "payment_type": payment_type,
        "avg_usage_gb": avg_usage_gb,
        "satisfaction_score": satisfaction_score,
        "signup_date": dates,
        "churned": churned,
    })

    df.loc[rng.choice(n, 26, replace=False), "total_charges"] = np.nan
    df.loc[rng.choice(n, 16, replace=False), "satisfaction_score"] = np.nan
    df.loc[rng.choice(n, 14, replace=False), "payment_type"] = np.nan
    df.loc[29, "tenure_months"] = -5.0
    df.loc[118, "satisfaction_score"] = 9.0
    df.loc[244, "total_charges"] = 12.0  # cross-column inconsistency with high tenure
    df.loc[66, "contract_type"] = "month-to-month"
    df.loc[175, "payment_type"] = " AutoPay "
    df.loc[312, ["monthly_charges", "support_tickets", "avg_usage_gb"]] = [420.0, 14.0, 950.0]

    dups = df.iloc[5:20].copy()
    df = pd.concat([df, dups], ignore_index=True)
    df.to_csv(path, index=False)
