import os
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
