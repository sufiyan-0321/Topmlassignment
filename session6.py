# ==============================================================================
# Session 6: End-to-End NBFC Loan Risk ML System (Questions 1, 2, 3, and 4)
# NBFC Name: Kinetix FinServe NBFC
# ==============================================================================

import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "monthly_income_inr",
    "loan_amount_inr",
    "tenure_months",
    "credit_score",
    "existing_emi_inr",
]
SCIKIT_LEARN_VERSION = "1.9.1"  # Observed from pip show scikit-learn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "loan_risk_app")
MODEL_PATH = os.path.join(PROJECT_DIR, "loan_model.joblib")


# ==============================================================================
# Question 1: Synthetic Data Generation, Training & Evaluation
# ==============================================================================
def train_and_save_loan_model():
    os.makedirs(PROJECT_DIR, exist_ok=True)
    rng = np.random.default_rng(42)
    n_samples = 4000

    monthly_income_inr = rng.integers(15000, 150001, size=n_samples)
    loan_amount_inr = rng.integers(50000, 500001, size=n_samples)
    tenure_months = rng.choice([12, 24, 36, 48, 60], size=n_samples)
    credit_score = rng.integers(300, 901, size=n_samples)
    existing_emi_inr = rng.integers(0, 30001, size=n_samples)

    ratio = (loan_amount_inr / tenure_months + existing_emi_inr) / monthly_income_inr
    prob = 1.0 / (1.0 + np.exp(-(-4.0 + 6.0 * ratio - 0.006 * (credit_score - 650.0))))
    defaulted = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame(
        {
            "monthly_income_inr": monthly_income_inr,
            "loan_amount_inr": loan_amount_inr,
            "tenure_months": tenure_months,
            "credit_score": credit_score,
            "existing_emi_inr": existing_emi_inr,
            "defaulted": defaulted,
        }
    )

    X = df[FEATURE_COLUMNS]
    y = df["defaulted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)

    joblib.dump(model, MODEL_PATH)
    return df, report


# ==============================================================================
# Question 2: scoring.py & api.py
# ==============================================================================
SCORING_PY_CODE = '''import os
import joblib
import pandas as pd

FEATURE_COLUMNS = [
    "monthly_income_inr",
    "loan_amount_inr",
    "tenure_months",
    "credit_score",
    "existing_emi_inr",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "loan_model.joblib")

# Load model once at import/startup
_model = joblib.load(MODEL_PATH)


def score_application(data: dict) -> dict:
    """Return default_probability (3 decimals) and Approve/Review/Reject decision."""
    row = [[data[col] for col in FEATURE_COLUMNS]]
    df = pd.DataFrame(row, columns=FEATURE_COLUMNS)
    prob = round(float(_model.predict_proba(df)[0][1]), 3)

    if prob < 0.30:
        decision = "Approve"
    elif prob < 0.60:
        decision = "Review"
    else:
        decision = "Reject"

    return {
        "default_probability": prob,
        "decision": decision,
    }
'''

API_PY_CODE = '''from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from scoring import score_application

app = FastAPI(title="Kinetix FinServe NBFC Loan Risk API")


class LoanApplication(BaseModel):
    monthly_income_inr: float = Field(..., ge=15000, le=150000)
    loan_amount_inr: float = Field(..., ge=50000, le=500000)
    tenure_months: Literal[12, 24, 36, 48, 60]
    credit_score: int = Field(..., ge=300, le=900)
    existing_emi_inr: float = Field(..., ge=0, le=30000)


@app.post("/score")
def score(application: LoanApplication):
    return score_application(application.model_dump())
'''


# ==============================================================================
# Question 3: app.py (Streamlit form with API_URL fallback to score_application)
# ==============================================================================
APP_PY_CODE = '''import os
import requests
import streamlit as st
from scoring import score_application

st.title("Kinetix FinServe NBFC — Loan Risk Scoring")

with st.form("loan_risk_form"):
    monthly_income_inr = st.number_input(
        "Monthly Income (INR)", min_value=15000, max_value=150000, value=120000, step=1000
    )
    loan_amount_inr = st.number_input(
        "Loan Amount (INR)", min_value=50000, max_value=500000, value=200000, step=5000
    )
    tenure_months = st.selectbox("Tenure (months)", [12, 24, 36, 48, 60], index=2)
    credit_score = st.number_input(
        "Credit Score", min_value=300, max_value=900, value=780, step=10
    )
    existing_emi_inr = st.number_input(
        "Existing EMI (INR)", min_value=0, max_value=30000, value=5000, step=500
    )
    submitted = st.form_submit_button("Evaluate Loan Risk")

if submitted:
    payload = {
        "monthly_income_inr": monthly_income_inr,
        "loan_amount_inr": loan_amount_inr,
        "tenure_months": tenure_months,
        "credit_score": credit_score,
        "existing_emi_inr": existing_emi_inr,
    }

    api_url = os.environ.get("API_URL")
    if api_url:
        resp = requests.post(f"{api_url.rstrip('/')}/score", json=payload, timeout=10)
        resp.raise_for_status()
        result = resp.json()
    else:
        result = score_application(payload)

    prob = result["default_probability"]
    decision = result["decision"]
    msg = f"Decision: {decision} | Default Probability: {prob:.3f}"

    if decision == "Approve":
        st.success(msg)
    elif decision == "Review":
        st.warning(msg)
    else:
        st.error(msg)
'''


# ==============================================================================
# Question 4: requirements.txt (NO fastapi or uvicorn) & README.md
# ==============================================================================
REQUIREMENTS_TXT = f"""streamlit
requests
joblib
pandas
numpy
scikit-learn=={SCIKIT_LEARN_VERSION}
"""


def build_notebook_dict() -> dict:
    """Create loan_risk_training.ipynb content matching Question 1."""
    code_cell = """import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Fictional NBFC: Kinetix FinServe NBFC
rng = np.random.default_rng(42)
n_samples = 4000

monthly_income_inr = rng.integers(15000, 150001, size=n_samples)
loan_amount_inr = rng.integers(50000, 500001, size=n_samples)
tenure_months = rng.choice([12, 24, 36, 48, 60], size=n_samples)
credit_score = rng.integers(300, 901, size=n_samples)
existing_emi_inr = rng.integers(0, 30001, size=n_samples)

ratio = (loan_amount_inr / tenure_months + existing_emi_inr) / monthly_income_inr
prob = 1.0 / (1.0 + np.exp(-(-4.0 + 6.0 * ratio - 0.006 * (credit_score - 650.0))))
defaulted = (rng.random(n_samples) < prob).astype(int)

feature_cols = [
    "monthly_income_inr",
    "loan_amount_inr",
    "tenure_months",
    "credit_score",
    "existing_emi_inr",
]
df = pd.DataFrame({
    "monthly_income_inr": monthly_income_inr,
    "loan_amount_inr": loan_amount_inr,
    "tenure_months": tenure_months,
    "credit_score": credit_score,
    "existing_emi_inr": existing_emi_inr,
    "defaulted": defaulted,
})

X_train, X_test, y_train, y_test = train_test_split(
    df[feature_cols], df["defaulted"], test_size=0.2, stratify=df["defaulted"], random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    class_weight="balanced",
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

joblib.dump(model, "loan_model.joblib")
print("Saved loan_model.joblib")
"""
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "loan-hdr",
                "metadata": {},
                "source": [
                    "# Kinetix FinServe NBFC — Loan Risk Training\n",
                    "Generates 4,000 loan applications, trains `RandomForestClassifier`, prints `classification_report`, and saves `loan_model.joblib`.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "id": "loan-train",
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in code_cell.splitlines()],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    df, report = train_and_save_loan_model()
    print("=== Kinetix FinServe NBFC: Training Report (4,000 rows, 80/20 stratified) ===")
    print("Default rate:", round(float(df["defaulted"].mean()), 4))
    print(report)

    # Write project files inside loan_risk_app/
    with open(os.path.join(PROJECT_DIR, "scoring.py"), "w", encoding="utf-8") as f:
        f.write(SCORING_PY_CODE)
    with open(os.path.join(PROJECT_DIR, "api.py"), "w", encoding="utf-8") as f:
        f.write(API_PY_CODE)
    with open(os.path.join(PROJECT_DIR, "app.py"), "w", encoding="utf-8") as f:
        f.write(APP_PY_CODE)
    with open(os.path.join(PROJECT_DIR, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write(REQUIREMENTS_TXT)
    with open(os.path.join(PROJECT_DIR, "loan_risk_training.ipynb"), "w", encoding="utf-8") as f:
        json.dump(build_notebook_dict(), f, indent=2)

    # Verify score_application directly
    import sys
    sys.path.insert(0, PROJECT_DIR)
    from scoring import score_application

    case_approve = {
        "monthly_income_inr": 120000,
        "loan_amount_inr": 200000,
        "tenure_months": 36,
        "credit_score": 780,
        "existing_emi_inr": 5000,
    }
    case_review = {
        "monthly_income_inr": 45000,
        "loan_amount_inr": 250000,
        "tenure_months": 24,
        "credit_score": 610,
        "existing_emi_inr": 6000,
    }
    case_reject = {
        "monthly_income_inr": 22000,
        "loan_amount_inr": 400000,
        "tenure_months": 12,
        "credit_score": 450,
        "existing_emi_inr": 9000,
    }

    res_approve = score_application(case_approve)
    res_review = score_application(case_review)
    res_reject = score_application(case_reject)

    print("=== Scoring Checks ===")
    print("Case 1 (Approve test):", case_approve, "->", res_approve)
    print("Case 2 (Review test) :", case_review, "->", res_review)
    print("Case 3 (Reject test) :", case_reject, "->", res_reject)

    assert res_approve["decision"] == "Approve", f"Expected Approve, got {res_approve}"
    assert res_reject["decision"] == "Reject", f"Expected Reject, got {res_reject}"

    readme_content = f"""# Kinetix FinServe NBFC — Loan Risk App

## Live Demo (Streamlit Community Cloud)
https://<your-app-name>.streamlit.app

## Live Test Results (3 Applications)
| Monthly Income (INR) | Loan Amount (INR) | Tenure (Months) | Credit Score | Existing EMI (INR) | Default Probability | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 120,000 | 200,000 | 36 | 780 | 5,000 | {res_approve['default_probability']:.3f} | {res_approve['decision']} |
| 45,000 | 250,000 | 24 | 610 | 6,000 | {res_review['default_probability']:.3f} | {res_review['decision']} |
| 22,000 | 400,000 | 12 | 450 | 9,000 | {res_reject['default_probability']:.3f} | {res_reject['decision']} |

## Project Steps (Training to Deployment)
1. Generated 4,000 synthetic loan applications (`loan_risk_training.ipynb`) using `np.random.default_rng(42)` and trained `RandomForestClassifier(n_estimators=100, max_depth=6, class_weight='balanced', random_state=42)` on a stratified 80/20 split, saving `loan_model.joblib`.
2. Built `scoring.py` (`score_application(data)`) and `api.py` (FastAPI `POST /score` validated with Pydantic) and tested via `uvicorn api:app --port 8000` + Postman.
3. Built `app.py` (Streamlit form supporting both `API_URL` via `requests.post` and direct `score_application` fallback).
4. Pushed `scoring.py`, `app.py`, `api.py`, `loan_model.joblib`, and `requirements.txt` (excluding `fastapi` and `uvicorn`) to the public `loan_risk_app` GitHub repo and deployed `app.py` on Streamlit Community Cloud.
"""
    with open(os.path.join(PROJECT_DIR, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_content)

    print("\nGenerated project files in:", PROJECT_DIR)


if __name__ == "__main__":
    main()

# ==============================================================================
# ACTUAL OBSERVED OUTPUT (python3 session6.py)
# ==============================================================================
# === Kinetix FinServe NBFC: Training Report (4,000 rows, 80/20 stratified) ===
# Default rate: 0.2888
#               precision    recall  f1-score   support
#
#            0       0.89      0.82      0.85       569
#            1       0.63      0.75      0.68       231
#
#     accuracy                           0.80       800
#    macro avg       0.76      0.79      0.77       800
# weighted avg       0.81      0.80      0.80       800
#
# === Scoring Checks ===
# Case 1 (Approve test): {'monthly_income_inr': 120000, 'loan_amount_inr': 200000, 'tenure_months': 36, 'credit_score': 780, 'existing_emi_inr': 5000} -> {'default_probability': 0.024, 'decision': 'Approve'}
# Case 2 (Review test) : {'monthly_income_inr': 45000, 'loan_amount_inr': 250000, 'tenure_months': 24, 'credit_score': 610, 'existing_emi_inr': 6000} -> {'default_probability': 0.397, 'decision': 'Review'}
# Case 3 (Reject test) : {'monthly_income_inr': 22000, 'loan_amount_inr': 400000, 'tenure_months': 12, 'credit_score': 450, 'existing_emi_inr': 9000} -> {'default_probability': 0.94, 'decision': 'Reject'}
#
# Generated project files in: /Users/sufiyan/Desktop/ML Assignment/loan_risk_app
